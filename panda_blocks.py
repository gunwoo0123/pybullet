import time
import math
import pybullet as p
import pybullet_data

p.connect(p.GUI, options='--width=1200 --height=760')
p.setAdditionalSearchPath(pybullet_data.getDataPath())
for flag in (p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
    p.configureDebugVisualizer(flag, 0)
p.setGravity(0, 0, -9.81)
p.loadURDF('plane.urdf')
# Scale only the hand and fingers, including their collision geometry.
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
folder=Path(pybullet_data.getDataPath())/'franka_panda'
tree=ET.parse(folder/'panda.urdf'); scale=1.5
for mesh in tree.findall('.//mesh'):
    name=mesh.get('filename').removeprefix('package://')
    mesh.set('filename',(folder/name).resolve().as_posix())
def enlarge(node,key):
    if node is not None and key in node.attrib:
        node.set(key,' '.join(str(float(v)*scale) for v in node.get(key).split()))
for link in tree.findall('link'):
    if link.get('name') in ('panda_hand','panda_leftfinger','panda_rightfinger'):
        for m in link.findall('.//mesh'):
            m.set('scale',m.get('scale','1 1 1')); enlarge(m,'scale')
        for orig in link.findall('.//origin'): enlarge(orig,'xyz')
for j in tree.findall('joint'):
    if j.find('parent').get('link')=='panda_hand':
        enlarge(j.find('origin'),'xyz'); enlarge(j.find('limit'),'upper')
with TemporaryDirectory() as tmp:
    model=Path(tmp)/'panda_large_grip.urdf'; tree.write(model,encoding='utf-8')
    a=p.loadURDF(str(model),useFixedBase=True)
for size,y,color in [(.03,-.25,[.15,.45,1,1]),(.05,-.09,[.2,.8,.35,1]),(.07,.09,[1,.55,.12,1]),(.09,.25,[.8,.18,.3,1])]:
    half=[size/2]*3
    block=p.createMultiBody(650*size**3,p.createCollisionShape(p.GEOM_BOX,halfExtents=half),p.createVisualShape(p.GEOM_BOX,halfExtents=half,rgbaColor=color),[.52,y,size/2+.001])
    p.changeDynamics(block,-1,lateralFriction=.9)
for j in (9,10): p.changeDynamics(a,j,lateralFriction=1.2)
for j,v in enumerate([0,-.3,0,-2.2,0,2,.785]): p.resetJointState(a,j,v)
# Native Windows controls instead of the clipped OpenGL font.
import tkinter as tk
from tkinter import ttk
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
root=tk.Tk(); root.title('로봇팔 조종 패널'); root.geometry('420x440')
root.columnconfigure(0,weight=1)
vals=[]
for row,(name,lo,hi,start) in enumerate([('X · 앞뒤 (m)',.2,.8,.5),('Y · 좌우 (m)',-.5,.5,0),('Z · 높이 (m)',.015,.8,.4),('그리퍼 · 손가락 벌림 (m)',0,.06,.06)]):
    var=tk.DoubleVar(value=start); vals.append(var)
    tk.Scale(root,label=name,variable=var,from_=lo,to=hi,resolution=.001,orient='horizontal',font=('Malgun Gothic',11)).grid(row=row,column=0,sticky='ew',padx=16)
angles=ttk.Label(root,font=('Malgun Gothic',11)); angles.grid(row=4,column=0,pady=8)
orn = p.getQuaternionFromEuler([math.pi,0,0]); center=[.3,0,.35]
p.resetDebugVisualizerCamera(1.45,50,-25,center)
prev=None; step=0
try:
    while p.isConnected():
        keys=p.getKeyboardEvents()
        active=lambda k: bool(keys.get(k,0) & (p.KEY_IS_DOWN|p.KEY_WAS_TRIGGERED))
        dy=int(active(p.B3G_RIGHT_ARROW))-int(active(p.B3G_LEFT_ARROW))
        dp=int(active(p.B3G_UP_ARROW))-int(active(p.B3G_DOWN_ARROW))
        dz=int(active(ord('o')))-int(active(ord('i')))
        if active(ord('r')): p.resetDebugVisualizerCamera(1.45,50,-25,center)
        elif dy or dp or dz:
            cam=p.getDebugVisualizerCamera(); yaw,pitch,dist,target=cam[8:12]
            p.resetDebugVisualizerCamera(max(.35,min(4,dist+.009*dz)),yaw+.55*dy,max(-85,min(85,pitch+.45*dp)),target)
        if step%4==0: root.update()
        x,y,z,g=[v.get() for v in vals]
        q=p.calculateInverseKinematics(a,11,[x,y,z],orn,maxNumIterations=50)
        for j in range(7): p.setJointMotorControl2(a,j,p.POSITION_CONTROL,q[j],force=240)
        for j in (9,10): p.setJointMotorControl2(a,j,p.POSITION_CONTROL,g,force=20)
        p.stepSimulation()
        if step%12==0:
            pos=p.getLinkState(a,11,computeForwardKinematics=True)[4]
            if prev and math.dist(prev,pos)>.001: p.addUserDebugLine(prev,pos,[.1,.5,1],2,lifeTime=10)
            prev=pos
        if step%48==0:
            ang=[math.degrees(p.getJointState(a,j)[0]) for j in range(7)]
            labels=[f'J{i+1}: {v:.0f}°' for i,v in enumerate(ang)]
            angles.configure(text='    '.join(labels[:4])+'\n'+'    '.join(labels[4:]))
        step+=1; time.sleep(1/240)
except (KeyboardInterrupt,p.error,tk.TclError):
    pass
finally:
    if p.isConnected(): p.disconnect()
    print()
