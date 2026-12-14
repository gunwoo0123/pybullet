"""05. 강화학습 - 보고서의 '로봇이 시행착오를 거치며 스스로 배우는 강화학습 환경' 부분
2관절 로봇팔이 "정답 동작"을 전혀 모른 채, 시행착오만으로 손 끝을 목표 지점(빨간 공)에 가져가는 법을 배웁니다.

  1단계 [학습]  화면 없이(DIRECT 모드) 수천 번 시도하며 점점 나은 동작을 찾습니다. (약 1~3분)
  2단계 [결과]  학습 전/후 성공률을 비교하고, 학습 곡선을 브라우저 페이지(rl_result.html)로 보여줍니다.
  3단계 [시연]  3D 창(GUI 모드)에서 학습된 로봇팔이 무작위 목표를 차례로 찾아가는 모습을 보여줍니다.

방법: 작은 신경망(정책)의 가중치에 잡음을 섞어 여러 개를 시험해 보고, 점수가 높았던 방향으로
      가중치를 조금씩 옮기는 '진화 전략(ES)' 방식입니다. (별도 강화학습 라이브러리 불필요)
  - 관측값: 손 끝에서 목표까지의 x, y 차이, 손 끝과 팔꿈치의 위치,
            그리고 '이 관절을 어느 쪽으로 돌리면 목표에 가까워지는가'를 나타내는 값 2개
  - 행동  : 두 관절의 회전 속도
  - 보상  : 손 끝이 목표에 가까울수록 높은 점수
"""
import json, os, tempfile, time, webbrowser
import numpy as np

# ================= [설정] =================
ITERATIONS = 60        # 학습 반복 횟수 (많을수록 잘 배우지만 오래 걸림)
POP = 10               # 한 번에 시험해 보는 정책 수(쌍)
TARGETS_PER_ITER = 3   # 반복마다 시험하는 목표 위치 수
STEPS = 45             # 한 번의 시도 길이 (45스텝 = 약 0.75초)
SIGMA, LR = 0.1, 0.05  # 잡음 크기, 학습 속도
L1, L2 = 0.40, 0.30    # 링크 길이 [m]
MAXV = 4.0             # 관절 최대 속도 [rad/s]
SUCCESS = 0.03         # 목표와 3cm 이내면 성공
SEED = 0
# ==========================================

OBS, HID, ACT = 8, 16, 2
N_PARAM = OBS * HID + HID + HID * ACT + ACT


def policy(theta, obs):
    """작은 신경망: 관측값 -> 두 관절의 속도 명령(-1~1)"""
    i = 0
    w1 = theta[i:i + OBS * HID].reshape(OBS, HID); i += OBS * HID
    b1 = theta[i:i + HID]; i += HID
    w2 = theta[i:i + HID * ACT].reshape(HID, ACT); i += HID * ACT
    b2 = theta[i:i + ACT]
    return np.tanh(np.tanh(obs @ w1 + b1) @ w2 + b2)


def make_obs(target, ee, elbow):
    d = target - ee
    r2 = ee - elbow                                   # 팔꿈치 기준 손 끝 위치
    c1 = ee[0] * d[1] - ee[1] * d[0]                  # 1번 관절을 돌렸을 때 목표에 가까워지는 정도
    c2 = r2[0] * d[1] - r2[1] * d[0]                  # 2번 관절을 돌렸을 때 목표에 가까워지는 정도
    return np.array([d[0], d[1], ee[0], ee[1], r2[0], r2[1], 30 * c1, 30 * c2])


def sample_target(rng):
    r = rng.uniform(0.25, 0.62)
    a = rng.uniform(-1.3, 1.3)                         # 팔 앞쪽 부채꼴 영역
    return np.array([r * np.cos(a), r * np.sin(a)])


def rollout(env, theta, target):
    obs = env.reset(target)
    total = 0.0
    for _ in range(STEPS):
        obs, dist = env.step(policy(theta, obs))
        total += -dist
    return total + (5.0 if dist < SUCCESS else 0.0), dist


def evaluate(env, theta, n=40, seed=123):
    rng = np.random.RandomState(seed)
    ok = 0
    for _ in range(n):
        _, d = rollout(env, theta, sample_target(rng))
        ok += d < SUCCESS
    return ok / n


def train(env, log=print):
    rng = np.random.RandomState(SEED)
    theta = rng.randn(N_PARAM) * 0.1
    curve = []
    t0 = time.time()
    for it in range(ITERATIONS):
        targets = [sample_target(rng) for _ in range(TARGETS_PER_ITER)]   # 모든 후보가 같은 목표로 시험
        eps = rng.randn(POP, N_PARAM)
        scores = np.zeros((POP, 2))
        for k in range(POP):
            for s, sign in enumerate((1, -1)):
                scores[k, s] = np.mean([rollout(env, theta + sign * SIGMA * eps[k], t)[0] for t in targets])
        # 점수를 순위로 바꿔 안정적으로 학습
        ranks = np.argsort(np.argsort(scores.ravel())).reshape(scores.shape) / (2 * POP - 1) - 0.5
        grad = ((ranks[:, 0] - ranks[:, 1])[:, None] * eps).sum(0) / (POP * SIGMA)
        theta = theta + LR * grad
        cur = np.mean([rollout(env, theta, t)[0] for t in targets])
        curve.append(float(cur))
        if it % 5 == 0 or it == ITERATIONS - 1:
            log(f"반복 {it + 1:3d}/{ITERATIONS}  평균 점수 {cur:7.2f}  ({time.time() - t0:.0f}초)")
    return theta, curve


class ArmEnv:
    """PyBullet 2관절 로봇팔 환경"""

    def __init__(self, gui=False):
        import pybullet as p
        self.p = p
        p.connect(p.GUI if gui else p.DIRECT)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
        p.setGravity(0, 0, 0)                           # 수평면에서 움직이는 팔이라 중력 영향 없음
        p.setTimeStep(1 / 240)
        path = os.path.join(tempfile.gettempdir(), "rl_arm2.urdf")
        with open(path, "w") as f:
            f.write(self.urdf())
        self.arm = p.loadURDF(path, useFixedBase=True)
        for j in (0, 1):                                # 기본 모터 해제 -> 우리가 속도 명령
            p.setJointMotorControl2(self.arm, j, p.VELOCITY_CONTROL, force=0)
        self.marker = None
        if gui:
            self._plane()
            p.loadURDF("plane.urdf")
            self.marker = p.createMultiBody(0, -1, p.createVisualShape(
                p.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0.1, 0.1, 0.8]), [0, 0, 0.05])
            p.resetDebugVisualizerCamera(1.5, 0, -75, [0.2, 0, 0])

    def _plane(self):
        import pybullet_data
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())
        return True

    @staticmethod
    def urdf():
        i = ('<inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>')

        def link(name, L, col):
            return (f'<link name="{name}">{i}<visual><origin xyz="{L/2} 0 0" rpy="0 1.5708 0"/>'
                    f'<geometry><cylinder radius="0.025" length="{L}"/></geometry>'
                    f'<material name="{name}"><color rgba="{col} 1"/></material></visual>'
                    '<visual><geometry><sphere radius="0.04"/></geometry>'
                    '<material name="k"><color rgba="0.15 0.15 0.15 1"/></material></visual></link>')
        return ('<?xml version="1.0"?><robot name="arm2">'
                f'<link name="base">{i}<visual><geometry><cylinder radius="0.06" length="0.04"/></geometry>'
                '<material name="b"><color rgba="0.3 0.3 0.3 1"/></material></visual></link>'
                + link("l1", L1, "0.2 0.5 0.9") + link("l2", L2, "0.9 0.6 0.2")
                + '<link name="ee"><inertial><mass value="0.1"/><inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>'
                  '<visual><geometry><sphere radius="0.03"/></geometry><material name="e"><color rgba="0.1 0.8 0.2 1"/></material></visual></link>'
                '<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><origin xyz="0 0 0.05"/>'
                '<axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" effort="50" velocity="6"/></joint>'
                f'<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="{L1} 0 0"/>'
                '<axis xyz="0 0 1"/><limit lower="-2.6" upper="2.6" effort="50" velocity="6"/></joint>'
                f'<joint name="je" type="fixed"><parent link="l2"/><child link="ee"/><origin xyz="{L2} 0 0"/></joint>'
                '</robot>')

    def ee(self):
        return np.array(self.p.getLinkState(self.arm, 2, computeForwardKinematics=True)[4][:2])

    def elbow(self):
        return np.array(self.p.getLinkState(self.arm, 1, computeForwardKinematics=True)[4][:2])

    def obs(self):
        return make_obs(self.target, self.ee(), self.elbow())

    def reset(self, target):
        p = self.p
        self.target = np.asarray(target)
        p.resetJointState(self.arm, 0, 0.0)
        p.resetJointState(self.arm, 1, 0.6)             # 항상 같은 시작 자세
        if self.marker is not None:
            p.resetBasePositionAndOrientation(self.marker, [target[0], target[1], 0.05], [0, 0, 0, 1])
        return self.obs()

    def step(self, action):
        p = self.p
        for j, a in zip((0, 1), action):
            p.setJointMotorControl2(self.arm, j, p.VELOCITY_CONTROL, targetVelocity=float(a) * MAXV, force=50)
        for _ in range(4):
            p.stepSimulation()
        return self.obs(), float(np.linalg.norm(self.target - self.ee()))

    def close(self):
        self.p.disconnect()


def write_report(curve, before, after, path):
    n = len(curve)
    lo, hi = min(curve), max(curve)
    pts = " ".join(f"{40 + 700 * i / max(n - 1, 1):.1f},{280 - 240 * (v - lo) / max(hi - lo, 1e-6):.1f}"
                   for i, v in enumerate(curve))
    html = f"""<!doctype html><meta charset="utf-8"><title>강화학습 결과</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;background:#10151c;color:#eee;padding:20px}}
.b{{display:inline-block;margin:10px 30px 10px 0;padding:14px 24px;background:#1c2530;border-radius:8px;font-size:22px}}
small{{display:block;font-size:13px;color:#9ab}}</style>
<h2>강화학습 결과: 2관절 로봇팔의 목표 찾아가기</h2>
<div class="b"><small>학습 전 성공률</small>{before * 100:.0f}%</div>
<div class="b"><small>학습 후 성공률</small>{after * 100:.0f}%</div>
<small>성공 = 0.75초 안에 손 끝이 목표의 {SUCCESS * 100:.0f}cm 이내에 도달 (처음 보는 목표 40개로 시험)</small>
<h3>학습 곡선 (반복할수록 평균 점수가 올라가면 학습이 되고 있는 것)</h3>
<svg width="780" height="320" style="background:#1c2530;border-radius:8px">
<polyline points="{pts}" fill="none" stroke="#4da3ff" stroke-width="2.5"/>
<text x="40" y="20" fill="#9ab" font-size="12">점수 {hi:.1f}</text><text x="40" y="304" fill="#9ab" font-size="12">점수 {lo:.1f}</text>
<text x="640" y="304" fill="#9ab" font-size="12">반복 횟수 {n}</text></svg>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    print("=== 1단계: 학습 (화면 없음) ===")
    env = ArmEnv(gui=False)
    rng = np.random.RandomState(SEED)
    before = evaluate(env, rng.randn(N_PARAM) * 0.1)
    theta, curve = train(env)
    after = evaluate(env, theta)
    env.close()
    np.save(os.path.join(here, "rl_policy.npy"), theta)
    print(f"=== 2단계: 결과 ===\n성공률  학습 전 {before * 100:.0f}%  ->  학습 후 {after * 100:.0f}%")
    out = os.path.join(here, "rl_result.html")
    write_report(curve, before, after, out)
    webbrowser.open("file:///" + out.replace("\\", "/"))

    print("=== 3단계: 3D 창에서 시연 (창을 닫으면 종료) ===")
    env = ArmEnv(gui=True)
    rng = np.random.RandomState(999)
    try:
        while env.p.isConnected():
            obs = env.reset(sample_target(rng))
            for _ in range(STEPS * 2):
                obs, dist = env.step(policy(theta, obs))
                time.sleep(1 / 60)
            print(f"최종 거리 {dist * 100:.1f} cm  ->  {'성공' if dist < SUCCESS else '실패'}")
            time.sleep(0.5)
    except Exception as e:
        print("종료:", type(e).__name__, e)


if __name__ == "__main__":
    main()
