"""All table bodies and figure coordinates, straight from results/*.csv."""
import pandas as pd, numpy as np, json
from scipy.special import digamma, polygamma
from theory import V_stop
R="../results/"; C=lambda r:np.log(r)+digamma(1+1/r); G={}
co=lambda x,y:" ".join(f"({a:.5g},{b:.5g})" for a,b in zip(x,y)); f=lambda v,d=1:f"{v:.{d}f}".replace("-","$-$"); ci=lambda a,b,d=1:f"[{f(a,d)}, {f(b,d)}]"
r=np.geomspace(.1,300,45); vs=np.array([V_stop(x)[0] for x in r])
G["C"]=co(r,C(r)); G["CS"]=co(r,r-vs); G["BL"]=co(r,np.log1p(r/2)); G["BU"]=co(r,np.log1p(r*np.exp(-np.euler_gamma))); G["K"]=co(r,1-C(r)/r); G["KS"]=co(r,vs/r)
G["GRID"]="\n".join(f"{D:.1f} & "+" & ".join(f"{D*D/2*L:.2f} & {100*(1-C(D*D/2*L)/(D*D/2*L)):.0f} & {20*C(D*D/2*L):.1f}" for L in (5,10,20,40))+r" \\" for D in (.2,.3,.5,.7,1.))
o=pd.read_csv(R+"e4_implant.csv"); c=o[o.rule=="cusum"]; F=o[o.rule=="filter"]
for g in ("gauss","real"): q=c[c.noise==g]; G["D_"+g]=co(q["drop"],q.delay_y); G["Q_"+g]=co(q["drop"],q.cost)
G["D_th"]=co([.2,2],[2.0457/(d*d/2) for d in (.2,2)])
for l in (.05,.13): q=F[(F.noise=="real")&(F.lam==l)]; G[f"F_{int(l*100)}"]=co(q["drop"]**2/2/l,q.cost)
rr=np.geomspace(.12,45,40); G["FT"]=co(rr,C(rr))
k=pd.read_csv(R+"e2b_calib_t_op_36.csv"); G["CAL"]=" ".join(f"({a:.3f},{b:.3f}) += (0,{h-b:.3f}) -= (0,{b-l:.3f})" for a,b,l,h in zip(k.predicted,k.realised,k.rlo,k.rhi))
nm=[("partial_op_36","Original, partial"),("full_op_36","Original, full"),("partial_op_60","60-month volatility"),("partial_vw_36","Value-weighted")]; E=[pd.read_csv(R+f"e7_{a}.csv",index_col=0) for a,_ in nm]
lab=dict(b="Alive Sharpe / in-sample, $b$",pi0=r"Dead on arrival, $\pi_0$",lam=r"Annual hazard, $\lambda$",delta=r"Share lost at death, $\delta$",nu=r"Tail index, $\nu$",sharpe_lost="Median Sharpe ratio lost",rho_med=r"Median detectability, $\rho$",kappa_med=r"Captured share, $\kappa(\rho)$")
G["MORT"]="\n".join(lab[p]+" & "+" & ".join(f(e.est[p],2 if p!="lam" else 3) for e in E)+r" \\"+"\n & "+" & ".join("--" if (p=="delta" and i==1) else ci(e.lo[p],e.hi[p],2 if p!="lam" else 3) for i,e in enumerate(E))+r" \\" for p in lab)
a,b=pd.read_csv(R+"e3_t_op_36.csv"),pd.read_csv(R+"e3_t_vw_36.csv"); G["MOD"]="\n".join(f"{x.model.capitalize()} & {x.k} & {f(x.gap)} & {ci(x.lo,x.hi)} & {f(y.gap)} & {ci(y.lo,y.hi)}"+r" \\" for (_,x),(_,y) in zip(a.iterrows(),b.iterrows()) if x.model!="partial death")
RN=dict(filter_partial="Filter, partial death",filter_full="Filter, full death",schedule_partial="Schedule, partial death",schedule_full="Schedule, full death",const_haircut="Constant haircut",one_shot="One-shot exit",trail60="Trailing 60-month mean",raw_is="In-sample Sharpe",never_leave="Never leave")
t=pd.read_csv(R+"e2b_rules_t_op_36.csv").set_index("rule"); G["RULE"]="\n".join(f"{RN[i]} & {f(t.util[i])} & "+("-- & --" if i=="filter_partial" else f"{f(t.filt_minus[i])} & {ci(t.lo[i],t.hi[i])}")+f" & {f(t.slope[i],2)} & {ci(t.slo[i],t.shi[i],2)} & {f(t.pfSR[i],2)}"+r" \\" for i in RN)
m=pd.read_csv(R+"e5_implied.csv").set_index("filter_minus"); G["IMP"]="\n".join(f"{RN[i]} & {f(m.model_mean[i])} & {ci(m.m_lo[i],m.m_hi[i])} & {f(m.realised[i])} & {f(m['quantile'][i],3)}"+r" \\" for i in RN if i in m.index)
T=[pd.read_csv(R+f"e2b_rules_{q}.csv").set_index("rule") for q in ("t_op_60","gauss_op_36","t_vw_36")]; G["ROB"]="\n".join(f"{RN[i]} & "+" & ".join(f"{f(q.filt_minus[i])} & {ci(q.lo[i],q.hi[i])}" for q in T)+r" \\" for i in RN if i!="filter_partial")+"\n"+r"\midrule"+"\nCalibration slope & "+" & ".join(f"{f(q.slope['filter_partial'],2)} & {ci(q.slo['filter_partial'],q.shi['filter_partial'],2)}" for q in T)+r" \\"
d=pd.read_csv(R+"e6_daily.csv"); G["DAY"]="\n".join(f"{x['lam']:.2f} & {x['drop']:.1f} & {x['rho']:.2f} & {x['theory_gauss']:.3f} & {x['m_gauss']:.3f} & {x['d_gauss']:.3f} & {x['d_t']:.3f} & ({x['se3']:.3f})"+r" \\" for _,x in d.iterrows())
q=pd.read_csv(R+"theory_mc2.csv"); z=pd.read_csv(R+"theory_mc.csv"); G["MC"]="\n".join(f"{x.rho:g} & {x.closed:.4f} & {x.dt02:.4f} & {x.dt01:.4f} & {x.dt005:.4f} & {x['limit']:.4f} & ({x.se:.4f})"+r" \\" for _,x in q.iterrows()); G["MCS"]="\n".join(f"{x.rho:g} & {x.Vstop:.4f} & {x.Vstop_mc:.4f} & ({x.Vstop_se:.4f})"+r" \\" for _,x in z.iterrows())
k2=pd.read_csv(R+"e2b_calib_t_jkp_world_ex_us_36.csv"); G["CALX"]=" ".join(f"({a:.3f},{b:.3f}) += (0,{h-b:.3f}) -= (0,{b-l:.3f})" for a,b,l,h in zip(k2.predicted,k2.realised,k2.rlo,k2.rhi)); assert ((k2.predicted>=k2.rlo)&(k2.predicted<=k2.rhi)).all()
u=pd.read_csv(R+"e9_us.csv"); G["PUR"]="\n".join(f"{K} & "+" & ".join(f"{f(u[(u.K==K)&(u.versus==v)].gap.iloc[0])} & {ci(u[(u.K==K)&(u.versus==v)].lo.iloc[0],u[(u.K==K)&(u.versus==v)].hi.iloc[0])}" for v in ("schedule(same par)","plain filter","constant haircut"))+r" \\" for K in (1,3,5,8))
def reg(z,n):
    o=pd.read_csv(R+("e4_implant.csv" if z=="us" else f"e4_implant_{z}.csv")); c=o[(o.rule=="cusum")&(o.noise=="real")]; el=[np.polyfit(np.log(c["drop"]),np.log(c[v]),1)[0] for v in ("delay_y","cost")]
    q=o[(o.rule=="filter")&(o.noise=="real")]; rho=q["drop"]**2/2/q.lam; mx=100*(q.cost/q.theory-1)[rho<=3].max(); e=pd.read_csv(R+("e9_us.csv" if z=="us" else f"e9_jkp_{z}.csv")); e=e[e.K==5].set_index("versus")
    return f"{n} & {f(el[0],2)} & {f(el[1],2)} & {mx:.0f} & "+" & ".join(f"{f(e.gap[v])} & {ci(e.lo[v],e.hi[v])}" for v in ("schedule(same par)","plain filter"))+r" \\"
G["REG"]="\n".join([reg("us","United States"),r"\midrule"]+[reg(a,b) for a,b in (("world_ex_us","World ex U.S."),("jpn","Japan"),("gbr","United Kingdom"),("emerging","Emerging markets"))])
w=pd.read_csv(R+"e2b_rules_t_jkp_world_ex_us_36.csv").set_index("rule"); G["XUS"]="\n".join(f"{RN[i]} & {f(w.util[i])} & "+("-- & --" if i=="filter_partial" else f"{f(w.filt_minus[i])} & {ci(w.lo[i],w.hi[i])}")+f" & {f(w.slope[i],2)} & {ci(w.slo[i],w.shi[i],2)}"+r" \\" for i in RN)
J=json.load(open(R+"illus.json")); q=J["path"]; G["PP"]=co(q["t"],q["p"]); 
for a,b in J["fac"].items(): G["P_"+a]=co(b["t"],b["p"])
def comp(z):  # split of the price, exact quadrature
    from decomp import split
    return split(z)
zz=np.geomspace(.1,100,25); sp=np.array([comp(z) for z in zz]); G["DA"]=co(zz,sp[:,0]); G["DT"]=co(zz,sp.sum(1)); assert np.allclose(sp.sum(1),C(zz))
o=pd.read_csv(R+"e4_implant_world_ex_us.csv"); q=o[(o.rule=="filter")&(o.noise=="real")].copy(); q["r"]=q["drop"]**2/2/q.lam; q=q.sort_values("r"); G["FX"]=co(q.r,q.cost)
o=pd.read_csv(R+"e4_implant.csv"); q=o[(o.rule=="filter")&(o.noise=="real")].copy(); q["r"]=q["drop"]**2/2/q.lam; q=q.sort_values("r"); G["FU"]=co(q.r,q.cost)
o=pd.read_csv(R+"e4_implant_world_ex_us.csv"); c=o[(o.rule=="cusum")&(o.noise=="real")]; G["D_x"]=co(c["drop"],c.delay_y); G["Q_x"]=co(c["drop"],c.cost)
ord_=["never_leave","raw_is","trail60","const_haircut","one_shot","schedule_full","schedule_partial","filter_full"]
G["IM"]=" ".join(f"({m.model_mean[i]:.2f},{n}) += ({m.m_hi[i]-m.model_mean[i]:.2f},0) -= ({m.model_mean[i]-m.m_lo[i]:.2f},0)" for n,i in enumerate(ord_,1)); G["IR"]=" ".join(f"({m.realised[i]:.2f},{n+.0})" for n,i in enumerate(ord_,1)); G["IL"]=",".join("{"+RN[i]+"}" for i in ord_)
v=lambda x,d=1:f"{x:.{d}f}"; mi=m.loc["schedule_partial"]; G["iS"]=v(mi.model_mean); G["iSl"]=v(mi.m_lo); G["iSh"]=v(mi.m_hi); G["iSq"]=v(100*mi["quantile"]); mc=m.loc["const_haircut"]; G["iC"]=v(mc.model_mean); G["iCq"]=v(100*mc["quantile"]); G["iO"]=v(-m.model_mean["oracle"]); G["iP"]=v(-m.model_mean["filter_true_par"]); G["iPs"]=v(100*m.model_mean["filter_true_par"]/m.model_mean["oracle"],0)
G["iN"]=str(sum(m.m_lo[i]<=m.realised[i]<=m.m_hi[i] for i in ord_))
t1=json.load(open(R+"e3_test_t_op_36.json")); t2=json.load(open(R+"e3_test_t_jkp_world_ex_us_36.json")); G["tB"]=str(t1["B"]); G["tP"]=v(t1["p"],3); G["tO"]=v(t1["obs"]); G["t9"]=v(t1["null99"]); G["xB"]=str(t2["B"]); G["xP"]=v(t2["p"],2)
e=E[0]; G["rL"],G["rH"]=v(e.lo.rho_med),v(e.hi.rho_med); G["kL"],G["kH"]=v(100*e.lo.kappa_med,0),v(100*e.hi.kappa_med,0); xx=pd.read_csv(R+"e7_partial_jkp_world_ex_us_36.csv",index_col=0); G["xr"],G["xrL"]=v(xx.est.rho_med),v(xx.lo.rho_med); G["xk"],G["xkL"],G["xkH"]=(v(100*xx[c].kappa_med,0) for c in ("est","lo","hi"))
E5=E+[xx]; G["MORT"]="\n".join(lab[p]+" & "+" & ".join(f(e.est[p],2 if p!="lam" else 3) for e in E5)+r" \\"+"\n & "+" & ".join("--" if (p=="delta" and i==1) else (f"[{f(e.lo[p],2)}, $>$100]" if e.hi[p]>100 else ci(e.lo[p],e.hi[p],2 if p!="lam" else 3)) for i,e in enumerate(E5))+r" \\" for p in lab)
from gen2 import add; add(G,co,f,ci,RN)
from gen3 import add3; add3(G,co,f,ci)
if __name__=="__main__":
    el=lambda r:(1-polygamma(1,1+1/r)/r)/C(r); print("elasticity wrt rho:",{x:round(float(el(x)),3) for x in (.5,1,1.868,5,10,100)})
    s=.52; print("hedged price at 1.87, R2 .48:",s*C(1.868/s),C(1.868))
    for k in ("PUR","REG","XUS","GRID","MORT","MOD","RULE","IMP","ROB","DAY"): print("==",k); print(G[k])
    x=o[(o.rule=="cusum")]; print([ (g,np.polyfit(np.log(x[x.noise==g]["drop"]),np.log(x[x.noise==g][v]),1)[0].round(2)) for g in ("gauss","real") for v in ("delay_y","cost")]); print(json.load(open(R+"e3_test_t_op_36.json")))
