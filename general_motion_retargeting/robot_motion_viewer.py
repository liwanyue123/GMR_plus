import os
import time
import mujoco as mj
import mujoco.viewer as mjv
import imageio
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting import ROBOT_XML_DICT, ROBOT_BASE_DICT, VIEWER_CAM_DISTANCE_DICT
from loop_rate_limiters import RateLimiter
import numpy as np
from rich import print


def draw_frame(
    pos,
    mat,
    v,
    size,
    joint_name=None,
    orientation_correction=R.from_euler("xyz", [0, 0, 0]),
    pos_offset=np.array([0, 0, 0]),
    rgba_list=None,
    width=0.005,
):
    """Draw an RGB (or custom) triad at ``pos`` with rotation ``mat`` (3x3)."""
    if rgba_list is None:
        rgba_list = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
    pos = np.asarray(pos, dtype=float) + np.asarray(pos_offset, dtype=float)
    mat = np.asarray(mat, dtype=float).reshape(3, 3)
    fix = orientation_correction.as_matrix()
    for i in range(3):
        geom = v.user_scn.geoms[v.user_scn.ngeom]
        mj.mjv_initGeom(
            geom,
            type=mj.mjtGeom.mjGEOM_ARROW,
            size=[0.01, 0.01, 0.01],
            pos=pos,
            mat=mat.flatten(),
            rgba=rgba_list[i],
        )
        if joint_name is not None:
            geom.label = joint_name
        mj.mjv_connector(
            v.user_scn.geoms[v.user_scn.ngeom],
            type=mj.mjtGeom.mjGEOM_ARROW,
            width=width,
            from_=pos,
            to=pos + size * (mat @ fix)[:, i],
        )
        v.user_scn.ngeom += 1


# Expected / IK targets: classic RGB. Robot bodies: CMY (easy to tell apart).
RGBA_TARGET = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
RGBA_ROBOT = [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1]]


def draw_robot_body_frames(
    model,
    data,
    viewer,
    body_names,
    size=0.12,
    show_name=False,
    rgba_list=None,
    width=0.006,
):
    """Draw world frames for MuJoCo bodies (actual robot IK links)."""
    if rgba_list is None:
        rgba_list = RGBA_ROBOT
    for body_name in body_names:
        try:
            bid = model.body(body_name).id
        except KeyError:
            continue
        pos = np.asarray(data.xpos[bid], dtype=float)
        mat = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
        draw_frame(
            pos,
            mat,
            viewer,
            size,
            joint_name=(body_name if show_name else None),
            rgba_list=rgba_list,
            width=width,
        )


class RobotMotionViewer:
    def __init__(self,
                robot_type,
                camera_follow=True,
                motion_fps=30,
                transparent_robot=0,
                # video recording
                record_video=False,
                video_path=None,
                video_width=640,
                video_height=480,
                keyboard_callback=None,
                ):
        
        self.robot_type = robot_type
        self.xml_path = ROBOT_XML_DICT[robot_type]
        self.model = mj.MjModel.from_xml_path(str(self.xml_path))
        self.data = mj.MjData(self.model)
        self.robot_base = ROBOT_BASE_DICT[robot_type]
        self.viewer_cam_distance = VIEWER_CAM_DISTANCE_DICT[robot_type]
        mj.mj_step(self.model, self.data)
        
        self.motion_fps = motion_fps
        self.rate_limiter = RateLimiter(frequency=self.motion_fps, warn=False)
        self.camera_follow = camera_follow
        self.record_video = record_video

        # Internal pause state (launch_passive doesn't auto-pause main loop)
        self.paused = False
        self.pause_key = ord(' ')  # spacebar
        # Last step() kwargs so wait_while_paused() can keep redrawing while blocked
        self._pause_snapshot = None

        # Wrap keyboard callback to support pause toggle
        def wrapped_key_callback(keycode):
            # First: handle pause toggle
            if keycode == self.pause_key:
                self.paused = not self.paused
                status = "⏸️ Paused" if self.paused else "▶️ Resumed"
                print(f"[bold green]{status} (Space pressed)[/bold green]")
            # Then: forward to user callback
            if keyboard_callback is not None:
                keyboard_callback(keycode)

        self.viewer = mjv.launch_passive(
            model=self.model,
            data=self.data,
            show_left_ui=False,
            show_right_ui=False, 
            key_callback=wrapped_key_callback
        )      

        self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = transparent_robot
        
        if self.record_video:
            assert video_path is not None, "Please provide video path for recording"
            self.video_path = video_path
            video_dir = os.path.dirname(self.video_path)
            
            if not os.path.exists(video_dir):
                os.makedirs(video_dir)
            self.mp4_writer = imageio.get_writer(self.video_path, fps=self.motion_fps)
            print(f"Recording video to {self.video_path}")
            
            # Initialize renderer for video recording
            self.renderer = mj.Renderer(self.model, height=video_height, width=video_width)

    def wait_while_paused(self):
        """
        阻塞主循环直到取消暂停（Space）。仅冻结「数据处理」时应在每帧 retarget 之前调用；
        否则 pause 只影响 step() 内的显示，IK/tqdm 仍会继续跑。
        """
        while self.paused and self.viewer.is_running:
            snap = self._pause_snapshot
            if snap is not None:
                self.step(**snap)
            else:
                self.viewer.sync()
                time.sleep(0.01)
        
    def step(self, 
            # robot data
            root_pos, root_rot, dof_pos, 
            # human data
            human_motion_data=None, 
            show_human_body_name=False,
            # scale for human point visualization
            human_point_scale=0.1,
            # human pos offset add for visualization    
            human_pos_offset=np.array([0.0, 0.0, 0]),
            # robot IK body frames (same links as ik_match_table keys)
            robot_ik_bodies=None,
            show_robot_body_name=False,
            robot_point_scale=None,
            # rate limit
            rate_limit=True, 
            follow_camera=True,
            ):
        """
        Visualize one frame. If paused, only refresh rendering (no physics update).

        When ``human_motion_data`` is set, draws expected IK targets (RGB).
        When ``robot_ik_bodies`` is set, also draws those MuJoCo body frames (CMY).
        """
        if robot_point_scale is None:
            robot_point_scale = human_point_scale
        self._pause_snapshot = {
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "human_motion_data": human_motion_data,
            "show_human_body_name": show_human_body_name,
            "human_point_scale": human_point_scale,
            "human_pos_offset": human_pos_offset,
            "robot_ik_bodies": robot_ik_bodies,
            "show_robot_body_name": show_robot_body_name,
            "robot_point_scale": robot_point_scale,
            "rate_limit": rate_limit,
            "follow_camera": follow_camera,
        }
        if self.paused:
            # ── PAUSED MODE: keep UI alive, but freeze robot state ──
            if follow_camera:
                self.viewer.cam.lookat = self.data.xpos[self.model.body(self.robot_base).id]
                self.viewer.cam.distance = self.viewer_cam_distance
                self.viewer.cam.elevation = -10

            # Redraw human + robot frames (e.g. static target pose)
            if human_motion_data is not None or robot_ik_bodies:
                self.viewer.user_scn.ngeom = 0
                if human_motion_data is not None:
                    for human_body_name, (pos, rot) in human_motion_data.items():
                        draw_frame(
                            pos,
                            R.from_quat(rot, scalar_first=True).as_matrix(),
                            self.viewer,
                            human_point_scale,
                            pos_offset=human_pos_offset,
                            joint_name=human_body_name if show_human_body_name else None,
                            rgba_list=RGBA_TARGET,
                        )
                if robot_ik_bodies:
                    draw_robot_body_frames(
                        self.model,
                        self.data,
                        self.viewer,
                        robot_ik_bodies,
                        size=robot_point_scale,
                        show_name=show_robot_body_name,
                    )

            self.viewer.sync()
            if rate_limit:
                self.rate_limiter.sleep()
            return  # ⬅️ early return, skip physics & recording

        # ── NORMAL MODE ──
        self.data.qpos[:3] = root_pos
        self.data.qpos[3:7] = root_rot  # quat: scalar-first for MuJoCo
        self.data.qpos[7:] = dof_pos
        
        mj.mj_forward(self.model, self.data)
        
        if follow_camera:
            self.viewer.cam.lookat = self.data.xpos[self.model.body(self.robot_base).id]
            self.viewer.cam.distance = self.viewer_cam_distance
            self.viewer.cam.elevation = -10  # 正面视角，轻微向下看
            # self.viewer.cam.azimuth = 180    # 正面朝向机器人
        
        if human_motion_data is not None or robot_ik_bodies:
            # Clean custom geometry
            self.viewer.user_scn.ngeom = 0
            if human_motion_data is not None:
                for human_body_name, (pos, rot) in human_motion_data.items():
                    draw_frame(
                        pos,
                        R.from_quat(rot, scalar_first=True).as_matrix(),
                        self.viewer,
                        human_point_scale,
                        pos_offset=human_pos_offset,
                        joint_name=human_body_name if show_human_body_name else None,
                        rgba_list=RGBA_TARGET,
                    )
            if robot_ik_bodies:
                draw_robot_body_frames(
                    self.model,
                    self.data,
                    self.viewer,
                    robot_ik_bodies,
                    size=robot_point_scale,
                    show_name=show_robot_body_name,
                )

        self.viewer.sync()
        if rate_limit:
            self.rate_limiter.sleep()

        if self.record_video:
            # Use renderer for proper offscreen rendering
            self.renderer.update_scene(self.data, camera=self.viewer.cam)
            img = self.renderer.render()
            self.mp4_writer.append_data(img)
    
    def close(self):
        self.viewer.close()
        time.sleep(0.5)
        if self.record_video:
            self.mp4_writer.close()
            print(f"Video saved to {self.video_path}")
