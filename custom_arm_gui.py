"""01. 나만의 로봇팔 (기구 설계 검증)  - 보고서의 '링크 길이, 관절 수, 관절 방향을 바꿔 가며 동작 확인' 부분
- 아래 [설정]만 바꿔서 실행하면 그 구조의 로봇팔이 3D 창에 생깁니다.
- 오른쪽 슬라이더로 관절을 하나씩 돌려 보거나, 'IK 모드' 버튼을 눌러 손 끝 목표 위치를 지정할 수 있어요.
"""
import os, time, tempfile
import numpy as np
import pybullet as p
import pybullet_data

# ================= [설정] 여기만 바꾸세요 =================
AXES = "zyyzyz"   # 글자 수 = 관절 수. 각 글자 = 그 관절의 '회전축'
                  #  z: 팔 전체를 수평으로 돌림/비틂,  y: 앞뒤(X-Z면)로 굽힘,  x: 좌우(Y-Z면)로 굽힘
LINK = 0.25       # 링크(팔 마디) 하나의 길이 [m]
# ==========================================================

BASE_H = 0.10
COLORS = ["0.9 0.3 0.3", "0.9 0.6 0.2", "0.9 0.9 0.3", "0.4 0.8 0.3", "0.3 0.7 0.9", "0.5 0.4 0.9"]
AXV = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}


def make_urdf(axes, L):
    inertial = ('<inertial><mass value="0.5"/><inertia ixx="0.001" ixy="0" ixz="0" '
                'iyy="0.001" iyz="0" izz="0.001"/></inertial>')
    s = ['<?xml version="1.0"?>', '<robot name="custom_arm">',
         f'<link name="link0">{inertial}<visual><origin xyz="0 0 {BASE_H/2}"/>'
         f'<geometry><cylinder radius="0.08" length="{BASE_H}"/></geometry>'
         '<material name="base"><color rgba="0.25 0.25 0.25 1"/></material></visual></link>']
    for i, a in enumerate(axes):
        col = COLORS[i % len(COLORS)]
        s.append(
            f'<link name="link{i+1}">{inertial}'
            f'<visual><origin xyz="0 0 {L/2}"/><geometry><cylinder radius="0.03" length="{L}"/></geometry>'
            f'<material name="m{i}"><color rgba="{col} 1"/></material></visual>'
            f'<visual><geometry><sphere radius="0.045"/></geometry>'
            f'<material name="k{i}"><color rgba="0.15 0.15 0.15 1"/></material></visual>'
            # 흰색 지느러미: z축 비틂 회전이 눈에 보이게
            f'<visual><origin xyz="0.05 0 {L*0.6}"/><geometry><box size="0.06 0.012 {L*0.4}"/></geometry>'
            f'<material name="f{i}"><color rgba="1 1 1 1"/></material></visual></link>')
        oz = BASE_H if i == 0 else L
        s.append(
            f'<joint name="j{i+1}" type="revolute"><parent link="link{i}"/><child link="link{i+1}"/>'
            f'<origin xyz="0 0 {oz}"/><axis xyz="{AXV[a]}"/>'
            '<limit lower="-3.1416" upper="3.1416" effort="100" velocity="2"/></joint>')
    n = len(axes)
    s.append(f'<link name="ee">{inertial}<visual><geometry><sphere radius="0.035"/></geometry>'
             '<material name="ee"><color rgba="1 0.1 0.1 1"/></material></visual></link>')
    s.append(f'<joint name="ee_fixed" type="fixed"><parent link="link{n}"/><child link="ee"/>'
             f'<origin xyz="0 0 {L}"/></joint></robot>')
    return "\n".join(s)


axes = "".join(c for c in AXES.lower() if c in "xyz")
N = len(axes)
assert N >= 1, "AXES에 x, y, z 중 하나 이상 입력하세요"
REACH = N * LINK + BASE_H

p.connect(p.GUI)
p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

urdf_path = os.path.join(tempfile.gettempdir(), "custom_arm.urdf")
with open(urdf_path, "w") as f:
    f.write(make_urdf(axes, LINK))
arm = p.loadURDF(urdf_path, useFixedBase=True)
EE = N  # 마지막 고정 링크(빨간 공) 번호

p.resetDebugVisualizerCamera(REACH * 2.4, 50, -25, [0, 0, REACH * 0.4])

# 슬라이더 (짧은 이름: 창이 좁아서 글자가 잘리지 않게)
joint_sl = [p.addUserDebugParameter(f"J{i+1} {a}", -180, 180, 0) for i, a in enumerate(axes)]
mode_btn = p.addUserDebugParameter("IK mode (click)", 1, 0, 0)   # 누를 때마다 모드 전환
tx = p.addUserDebugParameter("target X", -REACH, REACH, REACH * 0.5)
ty = p.addUserDebugParameter("target Y", -REACH, REACH, 0.0)
tz = p.addUserDebugParameter("target Z", 0.0, REACH, REACH * 0.5)

marker = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=0.025,
                           rgbaColor=[0.1, 0.9, 0.1, 0.6]), [0, 0, REACH * 0.5])

for j in range(N):  # 모터 힘 설정 (자세 유지)
    p.setJointMotorControl2(arm, j, p.POSITION_CONTROL, 0, force=100)

print(f"관절 {N}개 (축: {axes}), 링크 {LINK} m, 최대 도달 거리 약 {REACH:.2f} m")
print("카메라: Ctrl + 마우스 왼쪽 드래그(회전), 휠(확대/축소)")

prev, step = None, 0
try:
    while p.isConnected():
        ik_mode = int(p.readUserDebugParameter(mode_btn)) % 2 == 1
        if ik_mode:
            tgt = [p.readUserDebugParameter(s) for s in (tx, ty, tz)]
            p.resetBasePositionAndOrientation(marker, tgt, [0, 0, 0, 1])
            cur = [p.getJointState(arm, j)[0] for j in range(N)]
            q = p.calculateInverseKinematics(arm, EE, tgt, restPoses=cur,
                    lowerLimits=[-np.pi] * N, upperLimits=[np.pi] * N,
                    jointRanges=[2 * np.pi] * N, maxNumIterations=100)
            targets = list(q[:N])
        else:
            targets = [np.radians(p.readUserDebugParameter(s)) for s in joint_sl]
            p.resetBasePositionAndOrientation(marker, [0, 0, -1], [0, 0, 0, 1])
        for j in range(N):
            p.setJointMotorControl2(arm, j, p.POSITION_CONTROL, targets[j], force=100)
        p.stepSimulation()

        if step % 6 == 0:
            pos = p.getLinkState(arm, EE)[0]
            if prev is not None and np.linalg.norm(np.array(pos) - prev) > 1e-4:
                p.addUserDebugLine(prev, pos, [0.1, 0.5, 1], 2, lifeTime=8)   # 손 끝 궤적
            prev = np.array(pos)
        if step % 120 == 0:
            ang = [np.degrees(p.getJointState(arm, j)[0]) for j in range(N)]
            print(f"[{'IK' if ik_mode else '직접'}] 손끝 X={prev[0]:.2f} Y={prev[1]:.2f} Z={prev[2]:.2f} m | "
                  + " ".join(f"J{i+1}:{a:5.0f}" for i, a in enumerate(ang)))
        step += 1
        time.sleep(1 / 240)
except p.error:
    pass  # 창을 닫으면 종료
