"""04. 가상 카메라 - 보고서의 '일반 영상, 깊이 영상, 물체 구분 영상으로 영상 인식 연습' 부분
실행하면 (3D 창 없이) 가상 카메라로 장면을 찍고, 결과를 브라우저 페이지(camera_result.html)로 보여줍니다.
  1) 일반 영상(RGB)        : 카메라가 본 그대로의 그림
  2) 깊이 영상(Depth)      : 물체까지의 거리 (가까울수록 빨강, 멀수록 파랑)
  3) 물체 구분 영상(Seg)   : 물체마다 다른 색
  그리고 위 영상만 보고 물체의 화면 위치와 카메라까지의 거리를 계산해서, 실제 값과 비교한 표를 만듭니다.
  (= 영상 인식 프로그램이 정답과 얼마나 맞는지 시험해 보는 과정)
아래 [설정]의 카메라 위치를 바꿔 다시 실행하면 다른 각도에서 본 결과가 나옵니다.
"""
import base64, os, struct, webbrowser, zlib
import numpy as np
import pybullet as p
import pybullet_data

# ================= [설정] =================
CAM_POS = [1.2, -0.9, 0.9]      # 카메라 위치 [x, y, z] (m)
CAM_TARGET = [0.0, 0.0, 0.1]    # 카메라가 바라보는 점
W, H = 480, 360                 # 영상 크기(픽셀)
FOV = 60                        # 화각(도)
NEAR, FAR = 0.1, 5.0
# ==========================================


def png_bytes(img):
    """numpy 배열(H,W,3 uint8)을 PNG로 변환 (외부 라이브러리 불필요)"""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def b64(img):
    return "data:image/png;base64," + base64.b64encode(png_bytes(img)).decode()


p.connect(p.DIRECT)                       # 화면 없이 계산만 (카메라 영상은 DIRECT에서도 얻을 수 있음)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
plane = p.loadURDF("plane.urdf")
arm = p.loadURDF("franka_panda/panda.urdf", [-0.3, 0, 0], useFixedBase=True)
for j, v in zip(list(range(7)), [0, -0.3, 0, -2.2, 0, 2.0, 0.785]):
    p.resetJointState(arm, j, v)


def add(shape, color, pos, **kw):
    vkw = dict(kw)
    if "height" in vkw:                                  # 원통: 눈에 보이는 모양은 length, 충돌 모양은 height
        vkw["length"] = vkw.pop("height")
    vis = p.createVisualShape(shape, rgbaColor=color, **vkw)
    col = p.createCollisionShape(shape, **kw)
    return p.createMultiBody(0.2, col, vis, pos)


objs = {
    add(p.GEOM_SPHERE, [1, 0.1, 0.1, 1], [0.35, 0.15, 0.06], radius=0.06): "빨간 공",
    add(p.GEOM_BOX, [0.1, 0.8, 0.2, 1], [0.55, -0.15, 0.05], halfExtents=[0.05, 0.05, 0.05]): "초록 상자",
    add(p.GEOM_CYLINDER, [0.2, 0.3, 1, 1], [0.25, -0.35, 0.08], radius=0.04, height=0.16): "파란 원통",
    add(p.GEOM_BOX, [1, 0.9, 0.1, 1], [0.7, 0.25, 0.03], halfExtents=[0.08, 0.03, 0.03]): "노란 막대",
}
objs[arm] = "로봇팔"
objs[plane] = "바닥"
for _ in range(240):                       # 물체가 바닥에 자리 잡을 때까지 1초 시뮬레이션
    p.stepSimulation()

# ---------- 카메라로 촬영 ----------
view = p.computeViewMatrix(CAM_POS, CAM_TARGET, [0, 0, 1])
proj = p.computeProjectionMatrixFOV(FOV, W / H, NEAR, FAR)
_, _, rgb, depth_buf, seg = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER)
rgb = np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8)
depth_buf = np.reshape(depth_buf, (H, W))
seg = np.reshape(seg, (H, W))
# 깊이 버퍼(0~1) -> 실제 거리 [m] (카메라 앞 방향 거리)
depth = FAR * NEAR / (FAR - (FAR - NEAR) * depth_buf)

# 깊이 영상 색칠: 가까움=빨강, 멀음=파랑
d = np.clip((depth - depth.min()) / max(depth.max() - depth.min(), 1e-6), 0, 1)
depth_img = np.stack([255 * (1 - d), 255 * (1 - abs(2 * d - 1)), 255 * d], axis=2).astype(np.uint8)

# 물체 구분 영상 색칠: 물체 번호마다 다른 색
rng = np.random.RandomState(3)
palette = {uid: rng.randint(60, 255, 3) for uid in objs}
seg_img = np.zeros((H, W, 3), np.uint8)
seg_id = seg & 0xFFFFFF                    # 하위 24비트가 물체 번호 (배경은 -1)
for uid, c in palette.items():
    seg_img[seg_id == uid] = c

# ---------- 영상만 보고 물체 위치/거리 알아내기 ----------
f = 1 / np.tan(np.radians(FOV) / 2) * (H / 2)          # 초점거리 [픽셀]
cam_pos = np.array(CAM_POS)
fwd = np.array(CAM_TARGET) - cam_pos
fwd /= np.linalg.norm(fwd)
rows = []
for uid, name in objs.items():
    if uid in (plane, arm):                              # 바닥과 로봇팔은 표에서 제외
        continue
    ys, xs = np.nonzero(seg_id == uid)
    if len(xs) < 20:
        rows.append((name, "-", "-", "-", "-", "화면에 안 보임"))
        continue
    cx, cy = xs.mean(), ys.mean()                       # 영상 속 물체 중심 (픽셀)
    z_est = float(np.median(depth[ys, xs]))             # 깊이 영상으로 추정한 거리 (표면 기준)
    # 물체 중심(실제)까지 카메라 앞 방향 거리
    pos, _ = p.getBasePositionAndOrientation(uid)
    z_true = float(np.dot(np.array(pos) - cam_pos, fwd))
    rows.append((name, f"({cx:.0f}, {cy:.0f})", f"{len(xs)}", f"{z_est:.3f} m", f"{z_true:.3f} m",
                 f"{abs(z_est - z_true) * 100:.1f} cm"))

html = f"""<!doctype html><meta charset="utf-8"><title>가상 카메라</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;background:#10151c;color:#eee;padding:20px}}
.g{{display:flex;gap:14px;flex-wrap:wrap}}figure{{margin:0}}img{{border:1px solid #445;border-radius:4px}}
figcaption{{text-align:center;margin-top:6px}}table{{border-collapse:collapse;margin-top:18px}}
td,th{{border:1px solid #445;padding:6px 14px;text-align:center}}th{{background:#1c2530}}
.s{{color:#9ab;font-size:14px;max-width:1000px;line-height:1.6}}</style>
<h2>가상 카메라로 얻은 세 가지 영상</h2>
<div class="g">
<figure><img src="{b64(rgb)}"><figcaption>① 일반 영상</figcaption></figure>
<figure><img src="{b64(depth_img)}"><figcaption>② 깊이 영상 (가까움=빨강, 멀음=파랑)</figcaption></figure>
<figure><img src="{b64(seg_img)}"><figcaption>③ 물체 구분 영상</figcaption></figure></div>
<h2>영상만 보고 알아낸 값 vs 실제 값</h2>
<table><tr><th>물체</th><th>영상 속 중심 위치(픽셀)</th><th>차지한 픽셀 수</th><th>깊이 영상으로 추정한 거리</th><th>실제 거리</th><th>차이</th></tr>
{''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)}</table>
<p class="s">깊이 영상으로 잰 거리는 물체의 '보이는 겉면'까지의 거리이고, 실제 거리는 물체 '중심'까지의 거리라서
물체 크기만큼(수 cm) 차이가 나는 것이 정상입니다. 이처럼 시뮬레이션에서는 정답을 알고 있기 때문에,
영상 인식 프로그램이 맞게 인식하는지 실제 카메라 없이도 바로 시험할 수 있습니다.</p>"""
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_result.html")
with open(out, "w", encoding="utf-8") as fp:
    fp.write(html)
print("저장:", out)
for r in rows:
    print(r)
webbrowser.open("file:///" + out.replace("\\", "/"))
p.disconnect()
