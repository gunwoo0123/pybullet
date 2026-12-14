import time
import pybullet as p
import pybullet_data

# 1. 시뮬레이터 연결 (GUI: 3D 창 / DIRECT: 화면 없이 계산만)
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())  # 기본 모델 경로
p.setGravity(0, 0, -9.81)                               # 중력 설정

# 2. 환경과 로봇 불러오기
p.loadURDF("plane.urdf")                                        # 바닥
robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)  # 로봇팔(베이스 고정)
cube = p.loadURDF("cube_small.urdf", [0.5, 0, 0.05])            # 블록

# 3. 목표 위치(손 끝)를 주면 관절 각도를 계산 (역기구학)
END_EFFECTOR = 11
target = [0.5, 0.0, 0.4]
angles = p.calculateInverseKinematics(robot, END_EFFECTOR, target)

# 4. 관절 모터 제어 (위치 제어)
for joint in range(7):
    p.setJointMotorControl2(robot, joint, p.POSITION_CONTROL, angles[joint])

# 5. 시뮬레이션 실행
for step in range(1000):
    p.stepSimulation()          # 물리 계산 1스텝 (1/240초)
    time.sleep(1 / 240)         # 실제 시간 속도로 보기

# 6. 결과 측정 (정기구학)
hand = p.getLinkState(robot, END_EFFECTOR)[0]
print("손 끝 위치:", hand)
print("관절 각도(deg):", [round(p.getJointState(robot, j)[0] * 57.3, 1) for j in range(7)])

p.disconnect()
