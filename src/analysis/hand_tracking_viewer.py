from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget)

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
 (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
 (13,17),(17,18),(18,19),(19,20),(0,17)]
ANGLE_COLUMNS = [
 "thumb_mcp_flexion_deg","thumb_ip_flexion_deg",
 "index_mcp_flexion_deg","index_pip_flexion_deg","index_dip_flexion_deg",
 "middle_mcp_flexion_deg","middle_pip_flexion_deg","middle_dip_flexion_deg",
 "ring_mcp_flexion_deg","ring_pip_flexion_deg","ring_dip_flexion_deg",
 "little_mcp_flexion_deg","little_pip_flexion_deg","little_dip_flexion_deg"]

def arguments():
 p=argparse.ArgumentParser(description="Видео и параметры трекинга кисти")
 p.add_argument('--video',type=Path,required=True,help='Синхронизированное cam_N_synced.mp4')
 p.add_argument('--landmarks',type=Path,required=True)
 p.add_argument('--metrics',type=Path,required=True)
 p.add_argument('--velocities',type=Path,required=True)
 p.add_argument('--angular',type=Path,required=True,help='joint_angular_velocities.csv')
 p.add_argument('--summary',type=Path,required=True,help='hand_dynamics_summary.csv')
 p.add_argument('--camera',default='cam_1')
 p.add_argument('--fps',type=float,default=30.0)
 return p.parse_args()

class Viewer(QMainWindow):
 def __init__(self,a):
  super().__init__(); self.a=a; self.setWindowTitle('Hand Tracking Analyzer'); self.resize(1500,900)
  for p in [a.video,a.landmarks,a.metrics,a.velocities,a.angular,a.summary]:
   if not p.expanduser().is_file(): raise FileNotFoundError(f'Файл не найден: {p}')
  self.cap=cv2.VideoCapture(str(a.video))
  if not self.cap.isOpened(): raise RuntimeError(f'Не удалось открыть видео: {a.video}')
  self.n=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)); self.pos=0
  self.land=pd.read_csv(a.landmarks); self.met=pd.read_csv(a.metrics)
  self.vel=pd.read_csv(a.velocities); self.ang=pd.read_csv(a.angular); self.summary=pd.read_csv(a.summary)
  self.land=self.land[self.land.camera==a.camera].copy(); self.met=self.met[self.met.camera==a.camera].copy()
  self.vel=self.vel[self.vel.camera==a.camera].copy(); self.ang=self.ang[self.ang.camera==a.camera].copy(); self.summary=self.summary[self.summary.camera==a.camera].copy()
  for name,d in [('landmarks',self.land),('metrics',self.met),('velocities',self.vel)]:
   if 'sync_index' not in d or 'camera' not in d: raise ValueError(f'{name}: нет camera/sync_index')
  self.metmap={int(r.sync_index):r for _,r in self.met.iterrows()}
  self.landmap={int(k):v for k,v in self.land.groupby('sync_index')}
  self.velmap={int(k):v for k,v in self.vel.groupby('sync_index')}
  self.video_label=QLabel(); self.video_label.setMinimumSize(640,360); self.video_label.setAlignment(Qt.AlignCenter)
  self.video_label.setStyleSheet('background:#171717;color:white')
  self.info=QLabel(); self.info.setMinimumWidth(330); self.info.setAlignment(Qt.AlignTop); self.info.setTextFormat(Qt.RichText)
  self.info.setStyleSheet('background:#f3f4f6;color:#111827;padding:10px')
  self.land_combo=QComboBox(); self.land_combo.addItems([str(i) for i in range(21)]); self.land_combo.setCurrentText('8')
  self.angle_combo=QComboBox(); cols=[c for c in ANGLE_COLUMNS if c in self.met]
  if not cols: cols=[c for c in self.met if c.endswith('_flexion_deg')]
  if not cols: raise ValueError('В hand_metrics.csv не найдены углы *_flexion_deg')
  self.angle_combo.addItems(cols)
  self.speed_plot=pg.PlotWidget(title='Скорость выбранного ориентира'); self.speed_plot.setLabel('left','Скорость','px/s'); self.speed_plot.setLabel('bottom','Время','s'); self.speed_plot.showGrid(x=True,y=True,alpha=.25)
  self.speed_line=self.speed_plot.plot(pen=pg.mkPen('#16a34a',width=2)); self.speed_cursor=pg.InfiniteLine(angle=90,movable=False,pen='r'); self.speed_plot.addItem(self.speed_cursor)
  self.angle_plot=pg.PlotWidget(title='Угол выбранного сустава'); self.angle_plot.setLabel('left','Угол','deg'); self.angle_plot.setLabel('bottom','Время','s'); self.angle_plot.showGrid(x=True,y=True,alpha=.25)
  self.angle_line=self.angle_plot.plot(pen=pg.mkPen('#2563eb',width=2)); self.angle_cursor=pg.InfiniteLine(angle=90,movable=False,pen='r'); self.angle_plot.addItem(self.angle_cursor)
  self.angular_plot=pg.PlotWidget(title='Угловая скорость выбранного сустава'); self.angular_plot.setLabel('left','Угловая скорость','deg/s'); self.angular_plot.setLabel('bottom','Время','s'); self.angular_plot.showGrid(x=True,y=True,alpha=.25)
  self.angular_line=self.angular_plot.plot(pen=pg.mkPen('#d97706',width=2)); self.angular_cursor=pg.InfiniteLine(angle=90,movable=False,pen='r'); self.angular_plot.addItem(self.angular_cursor)
  self.play=QPushButton('Пауза'); self.slider=QSlider(Qt.Horizontal); self.slider.setRange(0,max(0,self.n-1)); self.frame_text=QLabel()
  controls=QHBoxLayout(); controls.addWidget(self.play); controls.addWidget(self.slider,1); controls.addWidget(self.frame_text)
  left=QWidget(); ll=QVBoxLayout(left); ll.addWidget(self.video_label,1); ll.addLayout(controls)
  right=QWidget(); rl=QVBoxLayout(right); selectors=QHBoxLayout(); selectors.addWidget(QLabel('Ориентир')); selectors.addWidget(self.land_combo); selectors.addWidget(QLabel('Сустав')); selectors.addWidget(self.angle_combo); rl.addLayout(selectors); rl.addWidget(self.info); rl.addWidget(self.speed_plot,1); rl.addWidget(self.angle_plot,1); rl.addWidget(self.angular_plot,1)
  split=QSplitter(Qt.Horizontal); split.addWidget(left); split.addWidget(right); split.setStretchFactor(0,3); split.setStretchFactor(1,2)
  root=QWidget(); layout=QVBoxLayout(root); layout.addWidget(split); self.setCentralWidget(root)
  self.timer=QTimer(self); self.timer.timeout.connect(self.next); self.timer.start(max(1,int(1000/a.fps)))
  self.running=True; self.play.clicked.connect(self.toggle); self.slider.sliderMoved.connect(self.show_frame)
  self.land_combo.currentTextChanged.connect(self.refresh); self.angle_combo.currentTextChanged.connect(self.refresh)
  self.show_frame(0)
 def toggle(self):
  self.running=not self.running; self.play.setText('Пауза' if self.running else 'Воспроизвести')
  if self.running: self.timer.start(max(1,int(1000/self.a.fps)))
  else: self.timer.stop()
 def next(self):
  if self.pos+1>=self.n: self.timer.stop(); self.running=False; self.play.setText('Воспроизвести'); return
  self.show_frame(self.pos+1)
 def show_frame(self,i):
  self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,frame=self.cap.read()
  if not ok: return
  self.pos=int(i); self.slider.blockSignals(True); self.slider.setValue(self.pos); self.slider.blockSignals(False)
  pts=self.landmap.get(self.pos); coords={}
  if pts is not None:
   for _,r in pts.iterrows():
    if pd.notna(r.x_px) and pd.notna(r.y_px): coords[int(r.landmark_id)]=(int(round(r.x_px)),int(round(r.y_px)))
   for x,y in CONNECTIONS:
    if x in coords and y in coords: cv2.line(frame,coords[x],coords[y],(60,220,100),2)
   for x,y in coords.values(): cv2.circle(frame,(x,y),4,(30,80,255),-1)
  rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); h,w,ch=rgb.shape
  q=QImage(rgb.data,w,h,ch*w,QImage.Format_RGB888).copy()
  self.video_label.setPixmap(QPixmap.fromImage(q).scaled(self.video_label.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
  self.frame_text.setText(f'Кадр {self.pos+1}/{self.n}'); self.update_info(); self.refresh()
 def update_info(self):
  r=self.metmap.get(self.pos)
  if r is None: self.info.setText(f'<b>{self.a.camera}</b><br>sync_index={self.pos}<br>Нет строки метрик'); return
  groups=[('Ладонь',['palm_width_px','palm_length_px']),('Длины пальцев',['thumb_length_px','index_length_px','middle_length_px','ring_length_px','little_length_px']),('Углы суставов',[c for c in ANGLE_COLUMNS if c in self.met])]
  out=[f'<h3>{self.a.camera} — sync_index {self.pos}</h3>',f"Время камеры: {r.get('camera_timestamp_ns','—')} нс"]
  for title,cols in groups:
   out.append(f'<h4>{title}</h4>')
   for c in cols:
    v=r.get(c,np.nan)
    if pd.notna(v): out.append(f'{c}: <b>{float(v):.2f} {"°" if c.endswith("_deg") else "px"}</b><br>')
  vdf=self.velmap.get(self.pos); lid=int(self.land_combo.currentText())
  if vdf is not None:
   sel=vdf[vdf.landmark_id==lid]
   if not sel.empty and pd.notna(sel.iloc[0].get('speed_px_s')):
    out.append(f'<h4>Динамика</h4>Скорость ориентира {lid}: <b>{sel.iloc[0].speed_px_s:.2f} px/s</b><br>')
  selected_angle=self.angle_combo.currentText()
  srow=self.summary[self.summary.joint_angle==selected_angle]
  if not srow.empty:
   sr=srow.iloc[0]
   out.append(f"<h4>Диапазон движения (за запись)</h4>ROM: <b>{float(sr.rom_deg):.2f} °</b><br>Минимум: {float(sr.min_angle_deg):.2f} °<br>Максимум: {float(sr.max_angle_deg):.2f} °<br>")
  adf=self.ang[(self.ang.sync_index==self.pos) & (self.ang.joint_angle==selected_angle)]
  if not adf.empty and pd.notna(adf.iloc[0].get('angular_velocity_deg_s')):
   out.append(f"Угловая скорость: <b>{float(adf.iloc[0]['angular_velocity_deg_s']):.2f} °/s</b><br>")
  self.info.setText(''.join(out))
 def refresh(self):
  lid=int(self.land_combo.currentText()); angle=self.angle_combo.currentText()
  d=self.vel[self.vel.landmark_id==lid].sort_values('sync_index')
  if not d.empty:
   t=(d.camera_timestamp_ns.to_numpy(float)-float(d.camera_timestamp_ns.iloc[0]))/1e9
   self.speed_line.setData(t,pd.to_numeric(d.speed_px_s,errors='coerce').to_numpy(float))
   cur=d[d.sync_index==self.pos]
   if not cur.empty: self.speed_cursor.setPos((float(cur.iloc[0].camera_timestamp_ns)-float(d.camera_timestamp_ns.iloc[0]))/1e9)
  d=self.met.dropna(subset=[angle]).sort_values('sync_index')
  if not d.empty:
   t=(d.camera_timestamp_ns.to_numpy(float)-float(d.camera_timestamp_ns.iloc[0]))/1e9
   self.angle_line.setData(t,pd.to_numeric(d[angle],errors='coerce').to_numpy(float))
   cur=d[d.sync_index==self.pos]
   if not cur.empty: self.angle_cursor.setPos((float(cur.iloc[0].camera_timestamp_ns)-float(d.camera_timestamp_ns.iloc[0]))/1e9)
  ad=self.ang[self.ang.joint_angle==angle].sort_values('sync_index')
  if not ad.empty:
   t=(ad.camera_timestamp_ns.to_numpy(float)-float(ad.camera_timestamp_ns.iloc[0]))/1e9
   self.angular_line.setData(t,pd.to_numeric(ad.angular_velocity_deg_s,errors='coerce').to_numpy(float))
   cur=ad[ad.sync_index==self.pos]
   if not cur.empty: self.angular_cursor.setPos((float(cur.iloc[0].camera_timestamp_ns)-float(ad.camera_timestamp_ns.iloc[0]))/1e9)
 def closeEvent(self,event): self.timer.stop(); self.cap.release(); event.accept()

def main():
 a=arguments(); app=QApplication(sys.argv); win=Viewer(a); win.show(); sys.exit(app.exec())
if __name__=='__main__':
 try: main()
 except Exception as e: print(f'Ошибка: {e}',file=sys.stderr); sys.exit(1)
