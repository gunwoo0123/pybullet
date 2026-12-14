"""02. 기구학·동역학 학습 - 슬라이더로 조종하고 관절에 걸리는 부담(토크)을 그래프로 확인
- PyBullet 3D 창: Franka Panda 로봇팔. 오른쪽 슬라이더로 손 끝 목표(X,Y,Z)와 물체 무게(Payload)를 정합니다.
- 웹 브라우저 그래프: 실행하면 브라우저가 자동으로 열리고, 관절 각도와 관절별 토크(모터 정격 대비 %)가
  실시간으로 바뀝니다. (matplotlib 필요 없음, 파이썬 기본 기능만 사용)
- 카메라: Ctrl + 마우스 왼쪽 드래그 = 회전, 휠 = 확대/축소. 종료: 3D 창 닫기
"""
import time, json, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import pybullet as p
import pybullet_data

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>관절 각도와 토크</title>
<style>
body{font-family:'Malgun Gothic',sans-serif;background:#10151c;color:#eee;margin:0;padding:18px 24px}
h2{margin:6px 0 4px;font-size:18px} .sub{color:#9ab;font-size:13px;margin-bottom:8px}
.row{display:flex;align-items:center;margin:7px 0}.nm{width:34px;font-weight:bold}
.track{position:relative;flex:1;height:22px;background:#26303c;border-radius:4px;overflow:hidden}
.range{position:absolute;top:0;height:100%;background:#3b4a5c}
.zero{position:absolute;top:0;width:2px;height:100%;background:#889}
.bar{position:absolute;top:4px;height:14px;border-radius:3px}
.mark{position:absolute;top:0;width:2px;height:100%;background:#f55}
.val{width:150px;text-align:right;font-variant-numeric:tabular-nums}
#title{font-size:20px;margin:6px 0 14px;padding:10px 14px;border-radius:6px;background:#1c2530}
.warn{background:#6a1d1d!important;color:#ffd0d0}
</style>
<div id="title">슬라이더를 움직여 보세요</div>
<h2>관절 각도 [deg]</h2><div class="sub">회색 영역 = 그 관절이 움직일 수 있는 범위, 파란 막대 = 현재 각도</div><div id="ang"></div>
<h2 style="margin-top:22px">관절 토크 [모터 정격 대비 %]</h2><div class="sub">초록 &lt; 60% &lt; 주황 &lt; 100% &lt; 빨강(모터 용량 부족), 빨간 세로선 = 100%</div><div id="tq"></div>
<script>
const A0=-200,A1=230,T1=150; const pa=d=>(d-A0)/(A1-A0)*100;
function build(id,n){let h='';for(let i=0;i<n;i++)h+=`<div class="row"><div class="nm">J${i+1}</div><div class="track" id="${id}t${i}"></div><div class="val" id="${id}v${i}"></div></div>`;document.getElementById(id).innerHTML=h;}
build('ang',7);build('tq',7);
async function tick(){try{const r=await fetch('/data');const d=await r.json();if(!d.ang)return;
 const t=document.getElementById('title');t.textContent=d.title;t.className=d.warn?'warn':'';
 for(let i=0;i<7;i++){
  const a=d.ang[i],lo=d.lo[i],hi=d.hi[i];const L=Math.min(pa(0),pa(a)),W=Math.abs(pa(a)-pa(0));
  document.getElementById('angt'+i).innerHTML=`<div class="range" style="left:${pa(lo)}%;width:${pa(hi)-pa(lo)}%"></div><div class="zero" style="left:${pa(0)}%"></div><div class="bar" style="left:${L}%;width:${W}%;background:#4da3ff"></div>`;
  document.getElementById('angv'+i).textContent=a.toFixed(0)+'°  ('+lo.toFixed(0)+'~'+hi.toFixed(0)+')';
  const pc=d.pct[i],c=pc<60?'#37c25a':pc<100?'#ff9c1a':'#ff3b3b';
  document.getElementById('tqt'+i).innerHTML=`<div class="bar" style="left:0;width:${Math.min(pc,T1)/T1*100}%;background:${c}"></div><div class="mark" style="left:${100/T1*100}%"></div>`;
  document.getElementById('tqv'+i).textContent=Math.abs(d.tau[i]).toFixed(1)+' N·m ('+pc.toFixed(0)+'%)';
 }}catch(e){}}
setInterval(tick,120);
</script></html>"""

STATE = {}                                   # 그래프로 보낼 최신 값


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/data"):
            body, kind = json.dumps(STATE).encode("utf-8"), "application/json"
        else:
            body, kind = PAGE.encode("utf-8"), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)           # 빈 포트 자동 선택
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{server.server_port}/"
webbrowser.open(URL)
print("그래프 주소:", URL, "(브라우저가 안 열리면 이 주소를 직접 열어 주세요)")

p.connect(p.GUI)
p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.loadURDF("plane.urdf")
arm = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
p.resetDebugVisualizerCamera(1.6, 50, -20, [0.3, 0, 0.3])

EE, ARM_J, FINGER_J = 11, list(range(7)), [9, 10]
MOV = ARM_J + FINGER_J
lower = [-2.90, -1.76, -2.90, -3.07, -2.90, -0.02, -2.90, 0.0, 0.0]
upper = [2.90, 1.76, 2.90, -0.07, 2.90, 3.75, 2.90, 0.04, 0.04]
ranges = [u - l for l, u in zip(lower, upper)]
rest = [0, -0.3, 0, -2.2, 0, 2.0, 0.785, 0.04, 0.04]
orn = p.getQuaternionFromEuler([np.pi, 0, 0])
RATED = np.array([87, 87, 87, 87, 12, 12, 12])            # 관절별 최대 토크 [N·m]
for j, v in zip(MOV, rest):
    p.resetJointState(arm, j, v)

sx = p.addUserDebugParameter("X", 0.25, 0.85, 0.5)
sy = p.addUserDebugParameter("Y", -0.5, 0.5, 0.0)
sz = p.addUserDebugParameter("Z", 0.10, 0.80, 0.4)
sm = p.addUserDebugParameter("Payload kg", 0.0, 5.0, 1.0)
payload = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_BOX, halfExtents=[0.03] * 3,
                            rgbaColor=[0.2, 0.3, 0.9, 1]), [0, 0, -1])
target_dot = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=0.02,
                               rgbaColor=[1, 0.2, 0.2, 0.7]), [0.5, 0, 0.4])


def torques(mass):
    q = [p.getJointState(arm, j)[0] for j in MOV]
    zero = [0.0] * len(MOV)
    tau_self = np.array(p.calculateInverseDynamics(arm, q, zero, zero))[:7]     # 팔 자체 무게
    lin, _ = p.calculateJacobian(arm, EE, [0, 0, 0], q, zero, zero)
    tau_pay = np.array(lin)[:, :7].T @ np.array([0, 0, mass * 9.81])            # 물체 무게: tau = J^T * F
    return tau_self + tau_pay


lo_d, hi_d = np.degrees(lower[:7]), np.degrees(upper[:7])
print("준비 완료: 3D 창 오른쪽 슬라이더를 움직이면 브라우저 그래프가 바뀝니다. (종료: 3D 창 닫기)")
last = None
try:
    while p.isConnected():
        vals = tuple(round(p.readUserDebugParameter(s), 3) for s in (sx, sy, sz, sm))
        changed = vals != last
        if changed:
            last = vals
            x, y, z, m = vals
            p.resetBasePositionAndOrientation(target_dot, [x, y, z], [0, 0, 0, 1])
            for _ in range(2):
                q = p.calculateInverseKinematics(arm, EE, [x, y, z], orn, lowerLimits=lower,
                        upperLimits=upper, jointRanges=ranges, restPoses=rest, maxNumIterations=100)
                for j in ARM_J:
                    p.resetJointState(arm, j, q[j])
            for j in FINGER_J:
                p.resetJointState(arm, j, 0.03)
            hand = np.array(p.getLinkState(arm, EE, computeForwardKinematics=True)[4])
            p.resetBasePositionAndOrientation(payload, hand if m > 0 else [0, 0, -1], [0, 0, 0, 1])
            ang = np.degrees([p.getJointState(arm, j)[0] for j in ARM_J])
            tau = torques(m)
            pct = np.abs(tau) / RATED * 100
            err = np.linalg.norm(hand - [x, y, z]) * 1000
            k = int(np.argmax(pct))
            warn = pct[k] >= 100
            title = (f"가장 큰 부담: J{k+1} {pct[k]:.0f}%" + ("  ⚠ 모터 용량 초과!" if warn else "")
                     + (f"   |   손 끝이 목표에 닿지 않음 (오차 {err:.0f} mm)" if err > 10 else f"   |   손 끝 오차 {err:.1f} mm"))
            STATE.update(ang=ang.tolist(), tau=tau.tolist(), pct=pct.tolist(), title=title,
                         warn=bool(warn), lo=lo_d.tolist(), hi=hi_d.tolist())
        time.sleep(1 / 60)
except Exception:
    import traceback
    traceback.print_exc()
    input("오류가 났습니다. 위 내용을 확인하고 Enter를 누르면 종료합니다.")
