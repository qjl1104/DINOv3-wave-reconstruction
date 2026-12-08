"""Plot the measured SUSTech 20 mm stereo segments and check the specified forcing."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from scipy.signal import detrend, periodogram


XYZ = ["x_mm", "y_mm", "z_mm"]
FPS = 50
FIRST, LAST = -120, 2196
FREQ_HZ, WAVE_HEIGHT_MM = 1.50, 22.0
TIME_CMAP = LinearSegmentedColormap.from_list("time_sustech", ["#414488", "#287d91", "#269a83", "#b49d36", "#cc622a"])
INK, TEAL = "#20343d", "#197c7a"


def read_tracks(folder, first=FIRST, last=LAST):
    points = pd.read_csv(folder / "reliable_points.csv").sort_values(["segment_id", "frame"])
    if points.empty or not np.isfinite(points[XYZ].to_numpy()).all():
        raise ValueError("The reliable stereo point table must contain finite measured points.")
    if points.duplicated(["segment_id", "frame"]).any() or not points.frame.between(first, last).all():
        raise ValueError("A segment has invalid frame indices.")
    xyz = points[XYZ].to_numpy()
    # The reference plane only rotates the plotted coordinates. It never moves
    # a reconstructed observation onto a plane or removes its segment median.
    center = xyz.mean(axis=0)
    _, _, vectors = np.linalg.svd(xyz - center, full_matrices=False)
    n = vectors[-1]
    if np.dot(n, -center) < 0:
        n = -n
    u = np.array([1., 0., 0.]) - n * n[0]
    u /= np.linalg.norm(u)
    basis = np.stack((u, np.cross(n, u), n))
    points[["u", "v", "h"]] = (xyz-center) @ basis.T
    points["t"] = (points.frame-first)/FPS
    tracks = list(points.groupby("segment_id", sort=True))
    count = points.groupby("frame").size().reindex(np.arange(first, last+1), fill_value=0)
    return points, tracks, count, center, basis


def configure_plot():
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":INK, "text.color":INK, "axes.edgecolor":"#9ba9ab",
                         "xtick.color":"#46575c", "ytick.color":"#46575c", "font.size":10,
                         "savefig.facecolor":"white", "path.simplify":True})


def draw_measured(folder, points, tracks, count, diameter=20):
    first, last = count.index[[0, -1]]
    duration = (last-first)/FPS
    fig = plt.figure(figsize=(14,9.2))
    grid = fig.add_gridspec(2,2, height_ratios=[1.6,1], width_ratios=[1,1],
                            left=.073, right=.975, top=.86, bottom=.105, wspace=.22, hspace=.45)
    space = fig.add_subplot(grid[0,0], projection="3d", proj_type="ortho")
    plan = fig.add_subplot(grid[0,1])
    occ = fig.add_subplot(grid[1,0])
    height = fig.add_subplot(grid[1,1])
    fig.text(.062,.951,f"{diameter} mm 标识物 · 双目三维轨迹",fontsize=25,fontweight="bold")
    fig.text(.062,.906,f"{len(tracks):,} 条轨迹片段   /   {len(points):,} 个实测三维点   /   {len(count):,} 对图像，{duration:.2f} 秒",
             fontsize=13,color="#486168")
    norm = Normalize(0,duration)
    all3, all2, c = [], [], []
    for _,g in tracks:
        a=g[XYZ].to_numpy(); b=g[["u","v"]].to_numpy()
        connected=np.diff(g.frame.to_numpy())==1
        all3.append(np.stack((a[:-1],a[1:]),axis=1)[connected])
        all2.append(np.stack((b[:-1],b[1:]),axis=1)[connected])
        c.append(g.t.to_numpy()[1:][connected])
    colors=TIME_CMAP(norm(np.concatenate(c)))
    space.add_collection3d(Line3DCollection(np.concatenate(all3),colors=colors,linewidths=.96,alpha=.88))
    plan.add_collection(LineCollection(np.concatenate(all2),colors=colors,linewidths=1.05,alpha=.94))
    span=np.ptp(points[XYZ].to_numpy(),axis=0)
    for col,setter in zip(XYZ,(space.set_xlim,space.set_ylim,space.set_zlim)):
        lo,hi=points[col].agg(["min","max"]); pad=max(3.,.05*(hi-lo))
        setter(lo-pad,hi+pad)
    space.set_box_aspect(np.maximum(span,5), zoom=1.14); space.view_init(elev=23,azim=-64)
    for axis in (space.xaxis, space.yaxis, space.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    space.set_xlabel("X（mm）",labelpad=4);space.set_ylabel("Y（mm）",labelpad=4);space.set_zlabel("Z（mm）",labelpad=1)
    space.tick_params(labelsize=8,pad=0)
    space.set_title("左相机坐标 · 三轴等比例",loc="left",fontsize=14,fontweight="bold",pad=4)
    plan.autoscale();plan.set_aspect("equal",adjustable="box");plan.margins(.05)
    plan.set_xlabel("u（mm）");plan.set_ylabel("v（mm）")
    plan.set_title("投影到平均水面 · 同色表示同一时刻",loc="left",fontsize=14,fontweight="bold",pad=10)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=TIME_CMAP),ax=plan,
                    orientation="horizontal",fraction=.06,shrink=.88,pad=.14,aspect=40)
    cb.set_label("自首个共同帧起的时间（s）",fontsize=9,labelpad=1)
    occ.fill_between((count.index-first)/FPS,0,count,color="#c4dfd9",step="mid")
    occ.plot((count.index-first)/FPS,count,color=TEAL,lw=.95)
    occ.set(xlim=(0,duration), ylim=(0,max(count)*1.12),xlabel="时间（s）",ylabel="同帧轨迹条数")
    occ.set_title("每帧实际重建的标识物",loc="left",fontsize=14,fontweight="bold",pad=9)
    for color,(identity,g) in zip(["#116e71","#bf672c","#62518c"],sorted(tracks,key=lambda s:-len(s[1]))[:3]):
        full = g.set_index("frame").h.reindex(np.arange(g.frame.min(),g.frame.max()+1))
        height.plot((full.index-first)/FPS,full,color=color,lw=.85,label=f"#{identity}")
    height.legend(loc="upper left",ncol=3,frameon=False,fontsize=9)
    height.set(xlim=(0,duration), xlabel="时间（s）",ylabel="法向位移（mm）")
    height.set_title("最长三条片段 · 相对平均水面的位移",loc="left",fontsize=14,fontweight="bold",pad=9)
    for ax in [plan,occ,height]:ax.grid(alpha=.17);ax.set_axisbelow(True)
    fig.text(.063,.027,"线段只连接同一轨迹的相邻实测帧。平均水面由三维点拟合，法向朝相机一侧；零点取该平面。",color="#52666a",fontsize=10)
    fig.savefig(folder/f"{diameter}mm_三维轨迹.png",dpi=160);plt.close(fig)


def window_metrics(tracks):
    # Six-second windows contain nine commanded periods. The harmonic fit uses
    # measured timestamps only; interpolation over short holes is for the FFT only.
    records=[]
    for sec in np.arange(3.,(LAST-FIRST)/FPS-2.99,1.0):
        start=FIRST+int((sec-3)*FPS);stop=start+6*FPS
        for identity,g in tracks:
            part=g[(g.frame>=start)&(g.frame<stop)]
            if len(part)<.85*(stop-start) or part.frame.iloc[-1]-part.frame.iloc[0]<.9*(stop-start):
                continue
            f=part.frame.to_numpy(); t=part.t.to_numpy()-sec; h=part.h.to_numpy()
            if np.max(np.diff(f))>5:
                continue
            omega=2*np.pi*FREQ_HZ*t
            design=np.column_stack((np.ones(len(t)),t,np.cos(omega),np.sin(omega)))
            coeff=np.linalg.lstsq(design,h,rcond=None)[0]
            residual=h-design@coeff
            hd=h-design[:,:2]@np.linalg.lstsq(design[:,:2],h,rcond=None)[0]
            frac=1-np.sum(residual**2)/max(np.sum(hd**2),1e-12)
            vals=np.interp(np.arange(f[0],f[-1]+1),f,h)
            freq,power=periodogram(detrend(vals),fs=FPS,window="hann",nfft=2048,scaling="spectrum")
            band=(freq>=.4)&(freq<=4.)
            peak_index=np.flatnonzero(band)[np.argmax(power[band])]
            log_power=np.log(np.maximum(power[peak_index-1:peak_index+2],1e-30))
            curvature=log_power[0]-2*log_power[1]+log_power[2]
            shift=.5*(log_power[0]-log_power[2])/curvature if curvature<0 else 0.
            free_peak=freq[peak_index]+np.clip(shift,-.5,.5)*(freq[1]-freq[0])
            records.append(dict(center_s=sec,segment_id=identity,observations=len(part),
                                fit_wave_height_mm=2*np.hypot(*coeff[-2:]),harmonic_r2=frac,
                                free_peak_hz=free_peak))
    return pd.DataFrame(records, columns=["center_s","segment_id","observations","fit_wave_height_mm","harmonic_r2","free_peak_hz"])


def cycle_metrics(tracks):
    # This time range describes the observed plateau in THIS recording. It is
    # only used after stereo tracking. Cycles use the floating marker's frame.
    records=[]
    for identity,g in tracks:
        part=g[g.t.between(19,37)]
        if len(part)<200:
            continue
        frames=part.frame.to_numpy(); t=part.t.to_numpy(); h=part.h.to_numpy()
        t0=t-t.mean()
        h=h-np.polyval(np.polyfit(t0,h,1),t0)
        up=np.flatnonzero((h[:-1]<=0)&(h[1:]>0)&(np.diff(frames)==1))
        tc=t[up]-h[up]/(h[up+1]-h[up])*(t[up+1]-t[up])
        for a,b,dt in zip(up[:-1],up[1:],np.diff(tc)):
            if not .4<=dt<=1. or np.any(np.diff(frames[a:b+2])!=1):
                continue
            interval=h[a+1:b+1]
            records.append(dict(segment_id=int(identity),start_frame=int(frames[a]),
                                end_frame=int(frames[b]),period_s=dt,crest_to_trough_mm=np.ptp(interval)))
    return pd.DataFrame(records,columns=["segment_id","start_frame","end_frame","period_s","crest_to_trough_mm"])


def plot_forcing(folder, windows, cycles):
    windows.to_csv(folder/"forcing_windows.csv",index=False)
    cycles.to_csv(folder/"crest_trough_cycles.csv",index=False)
    if windows.empty:return []
    groups=windows.groupby("center_s")
    summ=groups.agg(n=("segment_id","size"),H=("fit_wave_height_mm","median"),
                    r2=("harmonic_r2","median"),free_f=("free_peak_hz","median")).reset_index()
    summ["q10"]=groups.fit_wave_height_mm.quantile(.1).to_numpy()
    summ["q90"]=groups.fit_wave_height_mm.quantile(.9).to_numpy()
    fig,axes=plt.subplots(2,1,figsize=(10,6.3),sharex=True,gridspec_kw={"height_ratios":[1.2,1]})
    fig.subplots_adjust(left=.11,right=.97,bottom=.13,top=.81,hspace=.27)
    fig.text(.095,.938,"1.50 Hz 造波工况 · 轨迹时程核验",fontsize=21,fontweight="bold")
    plateau_note=""
    if not cycles.empty:
        plateau_note=f"　19–37 s 逐周期峰谷差中位 {cycles.crest_to_trough_mm.median():.1f} mm。"
    fig.text(.095,.878,"每个 6 秒窗口分别分析各条长轨迹，横坐标为窗口中心。"+plateau_note,fontsize=11,color="#52666a")
    ax=axes[0]
    for row in windows.itertuples():
        ax.scatter(row.center_s,row.fit_wave_height_mm,s=7,color="#519891",alpha=.17)
    ax.plot(summ.center_s,summ.H,color=TEAL,lw=2,label="各轨迹中位数")
    ax.axhline(WAVE_HEIGHT_MM,color="#a64f32",ls="--",lw=1.2,label="设定峰谷波高 22 mm")
    ax.set_ylim(0,1.19*max(WAVE_HEIGHT_MM,windows.fit_wave_height_mm.max()))
    ax.set_ylabel("1.50 Hz 分量的峰谷值（mm）");ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=9)
    axes[1].scatter(windows.center_s,windows.free_peak_hz,s=9,color="#775890",alpha=.27)
    axes[1].axhline(FREQ_HZ,color="#a64f32",ls="--",lw=1.2,label="设定 1.50 Hz")
    axes[1].set(xlim=(0,(LAST-FIRST)/FPS),ylim=(.3,4.12),ylabel="自由谱峰（Hz）",xlabel="自首个共同帧起的时间（s）")
    axes[1].legend(loc="upper left",frameon=False,fontsize=9)
    for ax in axes:ax.grid(alpha=.18);ax.set_axisbelow(True)
    fig.text(.096,.025,"上图用线性趋势加正余弦拟合。下图独立在 0.4–4 Hz 内找谱峰；每个点代表一条片段在一个窗口的结果。",color="#53676d",fontsize=9)
    fig.savefig(folder/"20mm_波高与频率核验.png",dpi=155);plt.close(fig)
    return summ.round(4).to_dict("records")


def viewer(folder, points, tracks, diameter=20, first=FIRST, last=LAST):
    xyz=[]; colors=[]; custom=[]
    for ident,g in tracks:
        previous_frame=None
        for r in g.itertuples():
            if previous_frame is None or r.frame!=previous_frame+1:
                xyz.append([None]*3);colors.append(0.);custom.append([None,None])
            xyz.append([round(r.x_mm,2),round(r.y_mm,2),round(r.z_mm,2)])
            colors.append(round(r.t,2));custom.append([int(ident),int(r.frame)])
            previous_frame=r.frame
    x,y,z=zip(*xyz)
    fig=go.Figure()
    scale=[[i/4,c] for i,c in enumerate(["#414488","#287d91","#269a83","#b49d36","#cc622a"])]
    fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode="lines",name="全部实测片段",customdata=custom,
                               line=dict(width=3,color=colors,colorscale=scale,cmin=0,cmax=(last-first)/FPS,
                                         colorbar=dict(title="时间 / s",thickness=11,len=.66)),
                               hovertemplate="#%{customdata[0]} · 帧 %{customdata[1]}<br>左机 XYZ = (%{x}, %{y}, %{z}) mm<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=[],y=[],z=[],mode="markers",name="选中帧",marker=dict(color="#d65731",size=5),
                               hovertemplate="%{text}<br>左机 XYZ = (%{x}, %{y}, %{z}) mm<extra></extra>"))
    fig.update_layout(template="plotly_white",autosize=True,showlegend=False,margin=dict(l=0,r=0,t=0,b=0),
                      scene=dict(aspectmode="data",uirevision=f"{diameter}mm",camera=dict(eye=dict(x=1.2,y=-1.3,z=-1.1),up=dict(x=0,y=-1,z=0)),
                                 **{name+"axis":dict(title=f"{name.upper()} / mm",range=[points[col].min()-15, points[col].max()+15])
                                    for name,col in zip("xyz",XYZ)}))
    plot=pio.to_html(fig,full_html=False,include_plotlyjs=True,div_id="measured",
                     default_height="100%",default_width="100%",config={"displayModeBar":False,"responsive":True,"scrollZoom":True})
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DIAMETER mm 标识物三维轨迹</title><style>*{box-sizing:border-box}body{margin:0;color:#20343d;font:15px 'Microsoft YaHei',sans-serif}
header{padding:15px 24px;border-bottom:1px solid #ccd8d6}h1{margin:0;font-size:22px}p{margin:7px 0;color:#53666b}
.controls{display:flex;align-items:center;gap:14px;padding:11px 24px;background:#edf3f1;flex-wrap:wrap}input[type=range]{width:min(40vw,580px)}
#plot{height:calc(100vh - 150px);min-height:400px}button{padding:5px 10px;cursor:pointer}output{font-variant-numeric:tabular-nums}</style>
<header><h1>DIAMETER mm 标识物 · 实测三维轨迹</h1><p>左相机坐标，单位 mm，三轴等比例。拖动旋转，滚轮缩放。</p></header>
<div class="controls"><button id="all">显示全部轨迹</button><label for="f">按帧查看</label>
<input type="range" id="f" min="FIRST_FRAME" max="LAST_FRAME" value="FIRST_FRAME" step="1"><output id="info"></output></div>
<div id="plot">PLOT_HERE</div><script>
const graph=document.getElementById('measured'), slider=document.getElementById('f'), info=document.getElementById('info');
const all=graph.data[0], frames=new Map();
for(let k=0;k<all.x.length;k++){const [id,frame]=all.customdata[k];if(frame===null)continue;
if(!frames.has(frame))frames.set(frame,[]);frames.get(frame).push(k);}
const description='N_SEG 条片段 · N_PTS 个三维点 · 全部时刻';info.textContent=description;
slider.addEventListener('input',()=>{const f=Number(slider.value),ids=frames.get(f)||[];
Plotly.restyle(graph,{visible:false},[0]);
Plotly.restyle(graph,{visible:true,x:[ids.map(i=>all.x[i])],y:[ids.map(i=>all.y[i])],z:[ids.map(i=>all.z[i])],
text:[ids.map(i=>'片段 #'+all.customdata[i][0])]},[1]);
info.textContent='原始帧 '+f+' · '+((f-FIRST_FRAME)/50).toFixed(2)+' s · '+ids.length+' 个实测点';});
document.getElementById('all').onclick=()=>{Plotly.restyle(graph,{visible:true},[0]);Plotly.restyle(graph,{visible:false},[1]);info.textContent=description;};
</script></html>"""
    # Keep the signed first frame parenthesized inside JS arithmetic.
    html=html.replace('((f-FIRST_FRAME)','((f-(FIRST_FRAME))').replace('FIRST_FRAME',str(first)).replace('LAST_FRAME',str(last))
    html=html.replace("DIAMETER",str(diameter))
    html=html.replace("N_SEG",str(len(tracks))).replace("N_PTS",f"{len(points):,}").replace("PLOT_HERE",plot)
    (folder/f"{diameter}mm_三维轨迹_可旋转.html").write_text(html,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    points,tracks,count,center,basis=read_tracks(folder)
    configure_plot();draw_measured(folder,points,tracks,count)
    windows=window_metrics(tracks)
    cycles=cycle_metrics(tracks)
    wave_summary=plot_forcing(folder,windows,cycles)
    viewer(folder,points,tracks)
    with (folder/"trajectories_3d_sustech20.pkl").open("wb") as fp:
        pickle.dump([g[["frame",*XYZ]].to_numpy(dtype=float) for _,g in tracks],fp)
    lengths=np.array([len(g) for _,g in tracks]); concurrent=count.to_numpy()
    report=dict(segments=len(tracks),measurements=len(points),frames=len(concurrent),span_s=(LAST-FIRST)/FPS,
                first_frame=FIRST,last_frame=LAST,median_segment_observations=float(np.median(lengths)),
                max_segment_observations=int(lengths.max()),
                segments_at_least={str(n):int(np.sum(lengths>=n)) for n in (30,50,100,250,500,1000,2000)},
                counts_min_median_max=np.percentile(concurrent,[0,50,100]).tolist(),
                frames_nonzero=int(np.count_nonzero(concurrent)),frames_at_least_3=int(np.sum(concurrent>=3)),
                plane_origin_left_mm=center.tolist(),plane_axes_rows=basis.tolist(),window_summary=wave_summary)
    if not cycles.empty:
        report["plateau_cycles"]=dict(interval_s=[19,37],cycles=len(cycles),segments=cycles.segment_id.nunique(),
                                      period_median_s=cycles.period_s.median(),
                                      crest_to_trough_p10_p50_p90_mm=cycles.crest_to_trough_mm.quantile([.1,.5,.9]).tolist())
    with (folder/"track_analysis.json").open("w",encoding="utf-8") as fp:
        json.dump(report,fp,ensure_ascii=False,indent=2,allow_nan=False)
    print({k:v for k,v in report.items() if k not in ("plane_axes_rows","window_summary")})


if __name__=="__main__":
    main()
