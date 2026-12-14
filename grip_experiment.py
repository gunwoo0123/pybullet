"""03. 그리퍼 설계 조건 실험 - 보고서의 '물체 크기, 마찰, 잡는 힘을 바꿔 놓치지 않는 조건 찾기' 부분
- 같은 동작(접근 → 하강 → 잡기 → 10cm 들어올리기 → 2초 유지)을 조건만 바꿔 자동으로 반복합니다.
- 결과를 표와 그림(grip_result.png)으로 정리해 '어느 조건부터 미끄러지는지' 보여 줍니다.
- 화면 없이 계산만 하므로(DIRECT) 빠릅니다. 한 가지 조건만 3D 창으로 보려면 WATCH를 설정하세요.
"""
import time
import numpy as np
import pybullet as p
import pybullet_data
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ================= [설정] =================
SIZES = [0.03, 0.05, 0.07]          # 블록 한 변의 길이 [m]  (기본 Panda 손가락 최대 벌림 = 8cm 이므로 8cm 미만)
FRICTIONS = [0.2, 0.5, 1.0, 1.5]    # 손가락-블록 마찰계수
FORCES = [0.5, 1, 2, 5, 10, 20]     # 손가락 하나당 힘 제한 [N]
WATCH = None                        # 예: (0.05, 0.5, 2)  → 이 조건 하나를 3D 창으로 천천히 보여 줌 (그다음 전체 실험)
# ==========================================

DT = 1 / 240
EE, ARM_J, FINGER_J = 11, list(range(7)), [9, 10]
lower = [-2.90, -1.76, -2.90, -3.07, -2.90, -0.02, -2.90, 0.0, 0.0]
upper = [2.90, 1.76, 2.90, -0.07, 2.90, 3.75, 2.90, 0.04, 0.04]
ranges = [u - l for l, u in zip(lower, upper)]
rest = [0, -0.3, 0, -2.2, 0, 2.0, 0.785, 0.04, 0.04]
LIFT, HOLD_T = 0.10, 2.0
MASS = 0.1                           # 블록 질량 [kg]


def run_trial(size, mu, force, gui=False):
    """한 조건을 실행하고 (결과 문자열, 최대 들어올림[m], 마지막 들어올림[m]) 반환"""
    p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    arm = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
    orn = p.getQuaternionFromEuler([np.pi, 0, 0])

    half = size / 2
    box = p.createMultiBody(
        MASS, p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, rgbaColor=[1, 0.55, 0, 1]),
        [0.5, 0.0, half])
    # 접촉 마찰 = (손가락 마찰) × (블록 마찰) 이므로 블록은 1.0으로 두고 손가락 마찰만 바꿈
    p.changeDynamics(box, -1, lateralFriction=1.0)
    for j in FINGER_J:
        p.changeDynamics(arm, j, lateralFriction=mu)
    if gui:
        p.resetDebugVisualizerCamera(0.9, 50, -20, [0.5, 0, 0.2])

    for j, v in zip(ARM_J + FINGER_J, rest):
        p.resetJointState(arm, j, v)

    def ik(pos):
        return p.calculateInverseKinematics(arm, EE, pos, orn, lowerLimits=lower, upperLimits=upper,
                                            jointRanges=ranges, restPoses=rest, maxNumIterations=60)

    gz = max(half, 0.03)                 # 손가락 끝이 블록 중간쯤 오는 높이
    hover = gz + 0.15
    # (이름, 손 끝 목표, 손가락 목표 위치, 시간[s])  손가락 0.04 = 활짝 열림, 0 = 닫힘
    phases = [("접근", [0.5, 0, hover], 0.04, 1.0),
              ("하강", [0.5, 0, gz], 0.04, 0.8),
              ("잡기", [0.5, 0, gz], 0.0, 0.7),
              ("들어올리기", [0.5, 0, gz + LIFT], 0.0, 1.0),
              ("유지", [0.5, 0, gz + LIFT], 0.0, HOLD_T)]

    start_z = p.getBasePositionAndOrientation(box)[0][2]
    prev = np.array(p.getLinkState(arm, EE, computeForwardKinematics=True)[4])
    max_lift = 0.0
    for name, tgt, grip, dur in phases:
        tgt = np.array(tgt)
        n = int(dur / DT)
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)                           # 부드러운 가속·감속
            q = ik(prev + (tgt - prev) * s)
            for j in ARM_J:
                p.setJointMotorControl2(arm, j, p.POSITION_CONTROL, q[j], force=240, maxVelocity=1.5)
            for j in FINGER_J:
                p.setJointMotorControl2(arm, j, p.POSITION_CONTROL, grip, force=force)
            p.stepSimulation()
            max_lift = max(max_lift, p.getBasePositionAndOrientation(box)[0][2] - start_z)
            if gui:
                time.sleep(DT)
        prev = tgt
    pos = np.array(p.getBasePositionAndOrientation(box)[0])
    hand = np.array(p.getLinkState(arm, EE, computeForwardKinematics=True)[4])
    final_lift = pos[2] - start_z
    with_hand = np.linalg.norm(pos[:2] - hand[:2]) < 0.04 and abs(pos[2] - hand[2]) < 0.05
    p.disconnect()

    if max_lift < 0.01:
        result = "못 듦"
    elif final_lift > LIFT * 0.7 and with_hand:
        result = "성공"
    else:
        result = "미끄러짐"
    return result, max_lift, final_lift


if WATCH is not None:
    print("눈으로 확인:", WATCH, run_trial(*WATCH, gui=True))

CODE = {"성공": 2, "미끄러짐": 1, "못 듦": 0}
grid = {s: np.zeros((len(FRICTIONS), len(FORCES)), dtype=int) for s in SIZES}
print(f"\n블록 {MASS*1000:.0f} g, 들어올림 {LIFT*100:.0f} cm, 유지 {HOLD_T:.0f} 초")
total = len(SIZES) * len(FRICTIONS) * len(FORCES)
done = 0
for size in SIZES:
    print(f"\n=== 블록 {size*100:.0f} cm ===")
    print("마찰\\힘[N] | " + " | ".join(f"{f:>5}" for f in FORCES))
    for a, mu in enumerate(FRICTIONS):
        row = []
        for b, force in enumerate(FORCES):
            res, mx, fin = run_trial(size, mu, force)
            grid[size][a, b] = CODE[res]
            row.append(f"{res:>5}")
            done += 1
        print(f"  {mu:>5}   | " + " | ".join(row), f"   ({done}/{total})")

# ---------- 결과 그림 ----------
cmap = ListedColormap(["#d9534f", "#f0ad4e", "#5cb85c"])
fig, axes = plt.subplots(1, len(SIZES), figsize=(4.6 * len(SIZES), 4.2), squeeze=False)
for ax, size in zip(axes[0], SIZES):
    ax.imshow(grid[size], cmap=cmap, vmin=0, vmax=2, aspect="auto", origin="lower")
    ax.set_xticks(range(len(FORCES))); ax.set_xticklabels(FORCES)
    ax.set_yticks(range(len(FRICTIONS))); ax.set_yticklabels(FRICTIONS)
    ax.set_xlabel("손가락 하나당 힘 제한 [N]"); ax.set_ylabel("마찰계수")
    ax.set_title(f"블록 {size*100:.0f} cm")
    for a in range(len(FRICTIONS)):
        for b in range(len(FORCES)):
            ax.text(b, a, {0: "못 듦", 1: "미끄러짐", 2: "성공"}[grid[size][a, b]],
                    ha="center", va="center", fontsize=8, color="white")
fig.suptitle("그리퍼 설계 조건별 파지 결과 (초록=성공, 주황=들었다 미끄러짐, 빨강=못 듦)")
fig.tight_layout()
fig.savefig("grip_result.png", dpi=150)
print("\n결과 그림 저장: grip_result.png")
plt.show()
