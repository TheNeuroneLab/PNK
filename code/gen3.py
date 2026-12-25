"""Numbers, tables and figures from the experiments requested by the referee (protocol 4). Called last by gen.py."""
import numpy as np, pandas as pd, json, os
from scipy.special import digamma
R="../results/"; C=lambda r:np.log(r)+digamma(1+1/r)
def add3(G,co,f,ci):
    v=lambda x,d=1:f"{x:.{d}f}"; J=lambda n:json.load(open(R+n)); pv=lambda p:v(p,3)
    T=lambda a,b,s="op":J(f"r1_test_{s}_{a}_{b}.json".replace(" ","").replace("+","-"))
    # ---- theory: cusum, revival
    from r8_cusum import total,best
    h=np.linspace(.02,6,40); t=[total(x,1.8683,True) for x in h]; G["CTt"]=co(h,[q[0] for q in t]); G["CTd"]=co(h,[q[2] for q in t]); G["CTf"]=co(h,[q[1] for q in t]); b=best(1.8683); G["CTo"]=co([b.x],[b.fun])
    r=np.geomspace(.5,100,32); G["CKl"]=co(r,1-C(r)/r); G["CKb"]=co(r,[1-best(x).fun/x for x in r]); r3=np.geomspace(1.86,100,30); G["CK3"]=co(r3,[max(0,1-total(np.log(20),x)/x) for x in r3])
    m=pd.read_csv(R+"r89_mc.csv"); G["MCN"]="\n".join(("\\midrule\n" if i==(m.kind=="cusum").sum() else "")+f"{x.case} & {x.exact:.4f} & {x.sim:.4f} & ({x.se:.4f})"+r" \\" for i,x in m.iterrows())
    # ---- models
    o=pd.read_csv(R+"r5_reboot_op.csv",index_col=0); g={"types + calendar decay":T("types + calendar decay","partial death"),"types + age decay":T("types + age decay","partial death"),"types + publication step":T("types + publication step","partial death"),"static types":J("e3_test_t_op_36.json"),"death + calendar decay":T("types + calendar decay","death + calendar decay")}
    nm=[("no premium","No premium"),("constant haircut","Constant haircut"),("publication step","Step at publication"),("smooth decay","Decay with age"),("calendar decay","Decay with calendar time"),None,("static types","Mixture of good and bad factors"),("types + publication step","Mixture and step at publication"),("types + age decay","Mixture and decay with age"),("types + calendar decay","Mixture and decay with calendar time"),None,("full death","Full death, $\\delta=1$"),("death + calendar decay","Partial death and decay with calendar time")]
    G["MODN"]="\n".join(r"\midrule" if x is None else f"{x[1]} & {int(o.k[x[0]])} & {f(o.gap[x[0]])} & {ci(o.lo[x[0]],o.hi[x[0]])} & {pv(g[x[0]]['p']) if x[0] in g else '--'}"+r" \\" for x in nm)
    G["MODnote"]="The tests use between 199 and 499 simulations."
    q=o.loc[["constant haircut","publication step","smooth decay","calendar decay"]]; G["MMlo"],G["MMhi"]=v(q.gap.min(),0),v(q.gap.max(),0); a=g["types + calendar decay"]; G["pTC"]=pv(a["p"]); G["oTC"]=v(a["obs"]); G["medTC"]=v(-a["med"]/2,0); G["gTC"]=v(o.gap["types + calendar decay"]); G["pTA"]=pv(g["types + age decay"]["p"]); n=g["death + calendar decay"]; G["pNEST"]=pv(n["p"]); G["gNEST"]=v(n["obs"]/2)
    k=pd.read_csv(R+"r7_fit_op.csv").set_index("spec"); G["lNEST"]=v(100*k.lam["FDC"]); G["cNEST"]=v(100*k.g["FDC"]); rv=T("partial death","partial death + revival"); G["gRV"]=v(rv["obs"]/2); G["pRV"]=pv(rv["p"]); x=pd.read_pickle(R+"r1_op.pkl")["partial death + revival"]; G["mRV"]=v(12/np.exp(x[2]),0); G["gMOM"]=v(k.ll["FDM"]-k.ll["FD"],0); assert abs(k.ll["FDRM"]-k.ll["FDM"])<.1
    z=pd.read_csv(R+"r5_hazard_null.csv").set_index("split"); G["HZlo"],G["HZhi"]=v(z.p.min(),2),v(z.p.max(),2); G["HZB"]="199"
    G["pSTC"]=pv(J("r7_test_op_STC_SD.json")["p"])
    # replace chi2 p-values in the hazard table
    import re
    for s,lab in (("data","Accounting data"),("tstat","$t$-statistic below median"),("era","Sample ends by median year"),("weibull","Weibull shape $k$")):
        L=G["HZ"].split("\n"); i=next(i for i,l in enumerate(L) if l.startswith(lab)); lr=re.search(r"& ([\d.]+) \([\d.]+\) \\\\",L[i]); assert abs(float(lr[1])-z.lr[s])<.35,(s,lr[1],z.lr[s]); L[i]=re.sub(r"\([\d.]+\) \\\\$",lambda m:f"({z.p[s]:.2f}) \\\\",L[i]); G["HZ"]="\n".join(L)
    # ---- price across specifications
    e=pd.read_csv(R+"e7_partial_op_36.csv",index_col=0); G["rhoU"]=v(e.est.rho_med); big=lambda x:"$>$100" if x>100 else v(x)
    def row(n,N,pi,lam,dl,sh,rho): c=C(rho); return f"{n} & {N} & {100*pi:.0f}\\% & {100*lam:.1f} & {dl:.2f} & {sh:.2f} & {rho:.2f} & {100*(1-c/rho):.0f} & {20*c:.1f}"+r" \\"
    A=[row("Main specification",202,e.est.pi0,e.est.lam,e.est.delta,e.est.sharpe_lost,e.est.rho_med), f" & & [{100*e.lo.pi0:.0f}, {100*e.hi.pi0:.0f}] & [{100*e.lo.lam:.1f}, {100*e.hi.lam:.1f}] & [{e.lo.delta:.2f}, {e.hi.delta:.2f}] & [{e.lo.sharpe_lost:.2f}, {e.hi.sharpe_lost:.2f}] & [{e.lo.rho_med:.2f}, {big(e.hi.rho_med)}] & [{100*e.lo.kappa_med:.0f}, {100*e.hi.kappa_med:.0f}] & "+r" \\"]
    def get(src,sp): d=pd.read_csv(R+f"r7_fit_{src}.csv").set_index("spec"); return d.loc[sp]
    P={"Unknown size":("op","SD"),"Momentum removed":("op","FDM"),"Unknown size, momentum removed":("op","SDM"),"Without microcaps":("nyse20","FD"),"Price above \\$5":("p5","FD"),"NYSE stocks only":("nyse","FD"),"Value-weighted":("vw","FD"),"Net of half the spread":("net0.5","FD"),"Net of the full spread":("net","FD"),"World ex U.S.":("jkp_world_ex_us","FD")}
    S={}
    for n,(s,sp) in P.items():
        d=get(s,sp); S[n]=d; sh=np.sqrt(d.rho*2*d.lam); 
        if n in ("Without microcaps","Net of half the spread","World ex U.S."): A.append(r"\midrule")
        A.append(row(n,int(d.N),d.pi0,d.lam,d.dl,sh,d.rho))
    G["PRC"]="\n".join(A); G["piSD"]=v(100*S["Unknown size"].pi0,0); G["lamSD"]=v(100*S["Unknown size"].lam); G["rhoSD"]=v(S["Unknown size"].rho); G["rhoFDM"]=v(S["Momentum removed"].rho)
    U=[e.est.rho_med]+[d.rho for d in S.values()]; K=[1-C(x)/x for x in U]; G["rhoMin"],G["rhoMax"]=v(min(U)),v(max(U)); G["kapMin"],G["kapMax"]=v(100*min(K),0),v(100*max(K),0); G["rhoMIC"],G["rhoNYS"],G["rhoNET"]=(v(S[k].rho) for k in ("Without microcaps","NYSE stocks only","Net of the full spread")); G["pMIC"],G["pP5"],G["pNYS"],G["pNET"]=(pv(J(f"r7_test_{q}_FT_FD.json")["p"]) for q in ("nyse20","p5","nyse","net")); G["_S"]=repr({k:(round(d.rho,2),round(100*d.kept),round(100*d.lam,1),round(d.pi0,2)) for k,d in S.items()})
    # ---- race
    t=pd.read_csv(R+"r3_op_1.csv").set_index("rule"); rx=pd.read_pickle(R+"rtx_op_1.pkl")["years"][0]; ry=pd.read_pickle(R+"rtx_jkp_world_ex_us_1.pkl")["years"][0]; G["Y0U"],G["Y0X"]=str(rx),str(ry)
    y,no="yes","--"; RN=[("SD","Filter",y,y),("sched_SD","Schedule",y,no),("SA","Decay learner",y,y),("FA","Age haircut",y,no),None,("S","Empirical Bayes",no,y),("haircut","Constant haircut",no,no),("raw_is","In-sample Sharpe ratio",no,no),("never_SD","Never leave",no,no),("trail60","Trailing mean",no,y)]
    gp=lambda t,k,z,d=1:"-- & --" if k==z else f"{f(t[z+'_gap'][k],d)} & {ci(t[z+'_lo'][k],t[z+'_hi'][k],d)}"
    G["RNEW"]="\n".join(r"\midrule" if x is None else f"{x[1]} & {x[2]} & {x[3]} & {f(t.util[x[0]])} & {t.s[x[0]]:.2f} & {gp(t,x[0],'sched_SD')} & {gp(t,x[0],'SD')}"+r" \\" for x in RN)
    def trip(a,t,k,z,d=1): G[a],G[a+"l"],G[a+"h"]=(f(t[z+c][k],d) for c in ("_gap","_lo","_hi"))
    trip("gSH",t,"haircut","sched_SD"); trip("gJP",t,"haircut","SA"); trip("gJE",t,"S","SA"); G["snl"]=v(100*t.s["never_SD"],0); G["gNL"]=v(t.sched_SD_gap["never_SD"]); G["gNLp"]=v(t.sched_SD_gap["never_SD"]/50); G["uF"],G["uS"],G["uEB"]=v(t.util["SD"]),v(t.util["sched_SD"]),v(t.util["S"])
    from rtx_eval import table
    q=table(pd.read_pickle(R+"rtx_op_1.pkl"),("FA",)).set_index("rule"); trip("gFA",q,"haircut","FA"); assert min(t.sched_SD_lo["haircut"],t.SA_lo["haircut"],q.FA_lo["haircut"])>0 and t.util[["SD","sched_SD","SA","FA"]].pipe(lambda s:s.max()-s.min())<3
    # ---- joint
    j=lambda s,w="":pd.read_csv(R+f"r6_{s}{w}.csv").assign(cov=lambda d:d["cov"].astype(str)).set_index(["cov","rule"])
    U_,X_=j("op_1"),j("jkp_world_ex_us_1"); xs=["0.1","0.2","0.3","0.5","0.7","0.9"]
    for a,d in (("U",U_),("X",X_)):
        for b,k in (("f","SD"),("s","sched_SD"),("h","haircut"),("n","never_SD")): G[f"J{a}{b}"]=co([float(x) for x in xs],[d.sr[(x,k)] for x in xs])
        G[f"SR{a}f"],G[f"SR{a}s"],G[f"SR{a}h"],G[f"SR{a}n"]=(v(d.sr[("0.5",k)],2) for k in ("SD","sched_SD","haircut","never_SD"))
    assert all(U_.sr[(x,"SD")]>=max(U_.sr[(x,k)] for k in ("sched_SD","never_SD","haircut")) for x in xs[:-1]) and all(X_.sr[("0.5",k)]>2.4 for k in ("SD","SA","S")) and all(X_.sr[("0.5",k)]<2.3 for k in ("sched_SD","never_SD","haircut","raw_is","trail60","FA"))
    def jt(d):
        o=[]
        for k,n in (("SD","Filter"),("sched_SD","Schedule"),("SA","Decay learner"),("S","Empirical Bayes"),("haircut","Constant haircut"),("raw_is","In-sample Sharpe ratio"),("never_SD","Never leave"),("trail60","Trailing mean")):
            a,b,e_=d.loc[("0.5",k)],d.loc[("0.7",k)],d.loc[("0.3",k)]; o.append(f"{n} & {a.sr:.2f} & "+("-- & -- & -- & -- & -- & --" if k=="SD" else " & ".join(f"{f(q.SD_dsr,2)} & {ci(q.SD_slo,q.SD_shi,2)}" for q in (e_,a,b)))+r" \\")
        return "\n".join(o)
    def j2(d,k): w=d.loc[("0.5",k)]; return f"{w.sr:.2f} & "+("-- & --" if k=="SD" else f"{f(w.SD_dsr,2)} & {ci(w.SD_slo,w.SD_shi,2)}")
    G["JT2"]="\n".join(f"{n} & {j2(U_,k)} & {j2(X_,k)}"+r" \\" for k,n in (("SD","Filter"),("sched_SD","Schedule"),("SA","Decay learner"),("S","Empirical Bayes"),("haircut","Constant haircut"),("raw_is","In-sample Sharpe ratio"),("never_SD","Never leave"),("trail60","Trailing mean")))
    G["JNT"]=r"\multicolumn{8}{@{}l}{\emph{United States}}\\"+"\n"+jt(U_)+"\n\\midrule\n"+r"\multicolumn{8}{@{}l}{\emph{World excluding the United States}}\\"+"\n"+jt(X_)
    w=U_.loc[("0.5","sched_SD")]; G["dU"],G["dUl"],G["dUh"]=v(w.SD_dsr,2),f(w.SD_slo,2),v(w.SD_shi,2)
    for a,k in (("s","sched_SD"),("h","haircut"),("n","never_SD"),("r","raw_is")): w=X_.loc[("0.5",k)]; assert w.SD_slo>0; G["dX"+a],G["dX"+a+"l"],G["dX"+a+"h"]=v(w.SD_dsr,2),v(w.SD_slo,2),v(w.SD_shi,2)
    # ---- groups
    GR=[("op_1","All stocks"),("nyse20_1","Without microcaps"),("p5_1","Price above \\$5"),("nyse_1","NYSE stocks only"),("vw_1","Value-weighted"),None,("net0.5_1","Net of half the spread"),("net_1","Net of the full spread")]; rows=[]; N_={}
    for x in GR:
        if x is None: rows.append(r"\midrule"); continue
        a=pd.read_csv(R+f"r3_{x[0]}.csv").set_index("rule"); d=j(x[0]); N_[x[0]]=a; nn=len(pd.read_pickle(R+f"rtx_{x[0]}.pkl")["info"]); assert a.SD_lo["never_SD"]>0 and d.sr[("0.5","SD")]>d.sr[("0.5","haircut")],x
        rows.append(f"{x[1]} & {nn} & {f(a.util['SD'])} & {f(a.util['haircut'])} & {gp(a,'haircut','SD')} & {gp(a,'never_SD','SD')} & {d.sr[('0.5','SD')]:.2f} & {d.sr[('0.5','haircut')]:.2f}"+r" \\")
    G["GRP"]="\n".join(rows); a=N_["net_1"]; G["uFN"]=v(a.util["SD"]); G["sFN"]=v(100*a.s["SD"],0); trip("gNS",a,"sched_SD","SD"); trip("gNH",a,"haircut","SD"); G["gMIC"]=v(N_["nyse20_1"].SD_gap["never_SD"]); G["gNYS"]=v(N_["nyse_1"].SD_gap["never_SD"]); G["_net"]=a.util.round(1).to_string()
    rows=[]
    for x in GR+[("jkp_world_ex_us_1","World ex U.S.")]:
        if x is None: continue
        d=j(x[0])
        for sh in ("0.3","0.5","0.7"): rows.append((x[1] if sh=="0.3" else "")+f" ({sh}) & {d.sr[(sh,'SD')]:.2f} & "+" & ".join(f"{f(d.SD_dsr[(sh,k)],2)} & {ci(d.SD_slo[(sh,k)],d.SD_shi[(sh,k)],2)}" for k in ("sched_SD","haircut","never_SD"))+r" \\")
    G["JGR"]="\n".join(rows); rows=[]
    for s,n in (("op","United States"),("jkp_world_ex_us","World excluding the United States")):
        rows.append((r"\midrule"+"\n" if rows else "")+r"\multicolumn{8}{@{}l}{\emph{"+n+r"}}\\")
        for c,(p,w,sh) in (("60 months",("1","_w60","0.5")),("120 months",("1","","0.5")),("240 months",("1","_w240","0.5")),("120 months, from sample end",("0","","0.5")),("Correlations ignored",("1","","1.0"))): d=j(f"{s}_{p}",w); rows.append(f"{c} & {d.sr[(sh,'SD')]:.2f} & "+" & ".join(f"{f(d.SD_dsr[(sh,k)],2)} & {ci(d.SD_slo[(sh,k)],d.SD_shi[(sh,k)],2)}" for k in ("sched_SD","haircut","never_SD"))+r" \\")
    G["JWN"]="\n".join(rows)
    # anatomy figure without node labels
    z=pd.read_csv(R+"x13_anatomy.csv"); A_,B_=z[z.panel=="op"].set_index("rule"),z[z.panel!="op"].set_index("rule"); s=[]
    for k,n,c,mk in (("never_leave","Never leave","riskred","*"),("raw_is","In-sample ratio","riskred!60","square*"),("trail60","Trailing mean","black!55","triangle*"),("const_haircut","Haircut","black!80","diamond*"),("one_shot","One-shot exit","riskblue!55","square*"),("filter_partial","Filter","riskblue","*"),("schedule_partial","Schedule","riskblue","triangle*")):
        s.append(f"\\addplot[{c},only marks,mark={mk},mark size=2.4pt] coordinates {{({A_.slope[k]:.3f},{A_['size'][k]:.0f})}};\n\\addlegendentry{{{n}}}\n\\addplot[{c},only marks,mark={mk.replace('*','o' if mk=='*' else '')},mark size=2.4pt,forget plot] coordinates {{({B_.slope[k]:.3f},{B_['size'][k]:.0f})}};")
    G["ANK"]="\n".join(s)
