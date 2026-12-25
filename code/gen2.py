"""Extension tables and figures. Called by gen.py; everything comes from results/x*.csv/json or exact formulas."""
import numpy as np, pandas as pd, json, os
from scipy.special import digamma, polygamma, gammaln, gammaincc
from scipy.stats import chi2
from theory_ext import C,H,crra
from data import panel
R="../results/"
def add(G,co,f,ci,RN):
    v=lambda x,d=1:f"{x:.{d}f}"
    # law of log wealth: x=ln(a/g), g~Gamma(a): density of x = g^a e^-g/Gamma(a)
    for i,r in enumerate((.5,1.8683,5)): a=1/r; x=np.linspace(-3,10,66); g=a*np.exp(-x); G[f"LW{i}"]=co(x,np.exp(a*np.log(g)-g-gammaln(a)))
    rr=np.geomspace(.1,100,41); G["PL"]=co(rr,gammaincc(1/rr,1/rr)); val=lambda r,g:np.log1p((g-1)*r/g)/(g-1)
    G["PW1"]=co(rr,C(rr)); G["KW1"]=co(rr,1-C(rr)/rr)
    for g in (2,5,10): G[f"PW{g}"]=co(rr,g*crra(rr,g)); G[f"KW{g}"]=co(rr,1-crra(rr,g)/val(rr,g))
    G["HI"]=co(rr,H(rr)); m=np.geomspace(1,100,31); q=1.8683; G["EV"]=co(m,C(m*q)/m/q); G["BR"]=co(m,m*C(10/m)/10)
    # theory table
    x=pd.read_csv(R+"x_theory_ext.csv"); nm={"mean log L":r"$\E\ln L_\infty$","var log L":r"$\operatorname{Var}\ln L_\infty$","P(L<1)":r"$\Prob(L_\infty<1)$","real-time price":r"$C(\rho)$","hindsight price":r"$\rho\,C'(\rho)$","power g=2":r"$\Pi_\gamma$, $\gamma=2$","power g=5":r"$\Pi_\gamma$, $\gamma=5$","power g=10":r"$\Pi_\gamma$, $\gamma=10$"}
    x["theory"]=x.theory.astype(float); G["XT"]="\n".join(n+" & "+" & ".join(f"{a.theory:.3f} & {a.sim:.3f}" for _,a in x[x.what==k].sort_values("rho").iterrows())+r" \\" for k,n in nm.items()); G["XTn"]=str(len(x)); G["XTz"]=v(np.ceil(x.z.astype(float).abs().max()*10)/10)
    # lifetimes
    L=pd.read_csv(R+"x_lifetimes.csv"); g=lambda k:L[L.life==k]; N={"h":"Hyperexponential, falling hazard","e":"Erlang, 4 stages","l":"Lognormal","w":"Weibull, rising hazard"}; z=np.geomspace(.22,115,36); G["LTc"]=co(z,C(z)); G["LSc"]=co(z,1-C(z)/z)
    for a in "he": G["LT"+a]=co(g(N[a]).rho,g(N[a]).price)
    for a in "helw": G["LS"+a]=co(g(N[a]).rho,g(N[a]).kept)
    e=g(N["e"]).iloc[0]; z=np.geomspace(3,115,12); G["LTa"]=co(z,np.log(z)+e.h-1-np.euler_gamma); o=L[(L.rho==1.87)&(L.life!="Exponential")]; G["LTlo"],G["LThi"]=v(100*o.kept.min(),0),v(100*o.kept.max(),0); G["LTse"]=v(np.ceil(L.se.max()*1000)/1000,3)
    assert (L.price<=L.gini_bound+3*L.se).all(); w=L[L.rho==100]; G["LTg"]=v(np.ceil((w.price-w.asym).abs().max()*100)/100,2)
    ln={"Exponential":"Exponential","Erlang, 2 stages":"Erlang, 2 stages","Erlang, 4 stages":"Erlang, 4 stages","Weibull, rising hazard":"Weibull, shape 2","Lognormal":"Lognormal","Hyperexponential, falling hazard":"Falling hazard"}
    G["LTT"]="\n".join(f"{n} & {g(k).gini.iloc[0]:.3f} & {g(k).h.iloc[0]:.3f} & "+" & ".join(f"{t.price:.3f} & {(t.gini_bound if t.rho<5 else t.asym):.3f}" for _,t in g(k)[g(k).rho.isin([.5,1.87,10,100])].iterrows())+r" \\" for k,n in ln.items())
    # thresholds, gradual
    t=pd.read_csv(R+"x1_thresholds.csv"); s=""
    for i,(h,q_) in enumerate(t.groupby(t.odds.round())):
        c=["black!45","riskblue!55","riskblue","riskred!60","riskred"][i]; s+=f"\\addplot[black!45,densely dotted,thin] coordinates {{(0.18,{q_.theory.iloc[0]:.3f}) (2.1,{q_.theory.iloc[0]:.3f})}};\n\\addplot[{c},mark=*,mark size=1.3pt] coordinates {{{co(q_['drop'],q_.cost)}}} node[right,font=\\scriptsize] {{$\\ln{h:.0f}$}};\n"
        lx=np.log(q_["drop"]); 
        if h in (5,100): G[f"TE{h:.0f}"]=v(np.polyfit(lx,np.log(q_.cost),1)[0],2); G[f"TD{h:.0f}"]=v(np.polyfit(lx,np.log(q_.delay),1)[0],2)
    G["THR"]=s.rstrip(); d=pd.read_csv(R+"x2_gradual.csv"); z=np.geomspace(.7,22,20); G["GRC"]=co(z,C(z))
    for y in (0,5,10): k=d[d.years==y]; G[f"G{y}"]=co(k.rho,k.cost); u=k[k["drop"]==.445].iloc[0]; G[f"GR{y}"]=v(u.cost,2); G[f"GS{y}"]=v(100*u.kept,0)
    # order test
    for a,s_ in (("U","op"),("X","jkp_world_ex_us")):
        j=json.load(open(R+f"x3_order_{s_}.json")); D=np.array(j["diff"]); assert len(D)==199 and D.min()>-150 and D.max()<100; h,b=np.histogram(D,bins=np.arange(-150,101,10)); nz=np.where(h>0)[0]; lo,hi=nz[0],nz[-1]; G["OH"+a]=co(list(b[[lo]])+list(b[lo:hi+2])+[b[hi+1]],[0]+list(h[lo:hi+1])+[0,0]); G["OHm"]=str(max(int(G.get("OHm","0")),int(np.ceil(h.max()/10)*10+5)))
        G[f"O{a}n"]=str(int((D<0).sum())); G[f"O{a}p"]=v(j["p"],3); G[f"O{a}m"]=v(-np.median(D),0); G[f"O{a}r"]=v(-j["rev"],0); G[f"O{a}l"]=v(100*np.median(j["lam_null"]))
    # hazards
    z=pd.read_csv(R+"x4_hazard.csv"); gn={("data","0"):"Accounting data",("data","1"):"Prices, trading, options",("data","2"):"Analysts, events, other",("tstat","0"):"$t$-statistic below median",("tstat","1"):"$t$-statistic above median",("era","0"):"Sample ends by median year",("era","1"):"Sample ends later"}; s=[]
    big=lambda x:"$>$100" if x>100 else v(x,2); last=None
    for _,q_ in z.iterrows():
        k=(q_.split,str(q_.group))
        if k in gn:
            if last and last!=q_.split: s.append(r"\midrule")
            df=2 if q_.split=="data" else 1; s.append(f"{gn[k]} & {q_.n:.0f} & {q_.est:.3f} & {ci(q_.lo,q_.hi,3)} & {q_.rho:.2f} & [{v(q_.rlo,2)}, {big(q_.rhi)}] & "+(f"{q_.lr:.1f} ({chi2.sf(q_.lr,df):.2f})" if last!=q_.split else "")+r" \\"); last=q_.split
    w=z[z.split=="weibull"].iloc[0]; s+= [r"\midrule",f"Weibull shape $k$ & {w.n:.0f} & {w.est:.2f} & {ci(w.lo,w.hi,2)} & -- & -- & {w.lr:.1f} ({chi2.sf(w.lr,1):.2f})"+r" \\"]; G["HZ"]="\n".join(s); G["WK"]=v(w.est,2); G["WL"]=v(w.lr); G["WKl"],G["WKh"]=v(w.lo,2),v(w.hi,2)
    # survival
    j=json.load(open(R+"x10.json")); G["XHr"]=v(100*j["ratio"],0); G["XHh"]=v(100*j["sure_h"],0); G["XHs"]=v(100*j["sure_rt"],0); s=pd.read_csv(R+"x10_survival.csv"); s=s[s.age<=35]; G["SVs"]=co(s.age,s.smoothed); G["SVe"]=co(s.age,s.schedule); G["SV10"],G["SV20"]=[v(100*s[s.age==a].smoothed.iloc[0],0) for a in (10,20)]
    for a,sr,fn in (("u","op","op_36"),("x","jkp:world_ex_us","jkp_world_ex_us_36")):
        e=pd.read_csv(R+f"e7_partial_{fn}.csv",index_col=0).est; rj=np.sort(12*(e.delta*e.b*panel(sr,36)[2].th.values)**2/e.s2/(2*e.lam)); assert abs(np.median(rj)-e.rho_med)<.02; p=np.linspace(.01,.99,34); p=p[np.quantile(rj,p)>=.05]; G["CD"+a]=co(np.quantile(rj,p),p)
        if a=="u": G["CD10"],G["CD90"]=v(np.quantile(rj,.1)),v(np.quantile(rj,.9))
    # rules
    nm2=dict(schedule_partial="Schedule",const_haircut="Constant haircut",one_shot="One-shot exit",never_leave="Never leave",trail36="Trailing 36 months",trail60="Trailing 60 months",trail120="Trailing 120 months",ewma60="Exponentially weighted",stop_neg60="Closed if mean negative",cusum="CUSUM exit",normal="Normal learner")
    def tab(fn):
        o=pd.read_csv(R+f"x7_rules_{fn}.csv"); a,b=o[o.bp==0].set_index("rule"),o[o.bp==25].set_index("rule"); return o,a,b,"\n".join([f"{n} & {a.turn[k]:.1f} & {f(a.gap[k])} & {ci(a.lo[k],a.hi[k])} & {f(b.gap[k])} & {ci(b.lo[k],b.hi[k])} & "+("-- & --" if k=="schedule_partial" else f"{f(b.sgap[k])} & {ci(b.slo[k],b.shi[k])}")+r" \\" for k,n in nm2.items()])
    o,a,b,G["CST"]=tab("op"); G["NLg"]=v(a.gap["normal"]); G["NGg"]=v(a.gap["stop_neg60"]); G["CF25"]=v(b.util["filter_partial"]); G["CT25"]=f(b.util["trail60"]); G["SH25"],G["SHl"],G["SHh"]=[v(b[c]["const_haircut"]) for c in ("sgap","slo","shi")]; _,ax,_,G["CSX"]=tab("jkp_world_ex_us"); G["NLx"]=v(-ax.gap["normal"]); [G.__setitem__(f"C{l}{bp}",v(o[(o.bp==bp)&(o.rule==k)].util.iloc[0])) for l,k in (("S","schedule_partial"),("F","filter_partial")) for bp in (10,25,50)]; G["TF"]=v(a.turn["filter_partial"])
    c=pd.read_csv(R+"x7_cum_op.csv",index_col=0)/1000; i=list(range(0,len(c),6))+[len(c)-1]
    for k,n in (("f","filter_partial"),("s","schedule_partial"),("h","const_haircut"),("t","trail60"),("n","never_leave")): G["CU"+k]=" ".join(f"({x:.1f},{y:.3f})" for x,y in zip(c.index[i],c[n].iloc[i])); print("cum",n,c[n].iloc[i].min().round(2),c[n].iloc[i].max().round(2))
    p=pd.read_csv(R+"x9_power.csv",index_col=0).iloc[:,0]; G["PWs"]=v(p.se); G["PWp"]=v(100*p.power,0); G["PWy"]=v(round(p.years,-1),0)
    # anatomy of utility
    from theory_ext import C as C_
    z=pd.read_csv(R+"x13_anatomy.csv"); U_,X_=z[z.panel=="op"].set_index("rule"),z[z.panel!="op"].set_index("rule")
    G["RULE"]="\n".join(l.replace(f(T0.util[i])+" & ",f(T0.util[i])+f" & {U_['size'][i]:.0f} & {U_.slope[i]:.2f} & ",1) for l,i,T0 in ((l,i,pd.read_csv(R+"e2b_rules_t_op_36.csv").set_index("rule")) for l,i in zip(G["RULE"].split("\n"),RN)))
    assert G["RULE"].count("&")==8*len(RN); G["ANu"],G["ANx"]=co(U_.slope,U_["size"]),co(X_.slope,X_["size"])
    for k,i in (("nl","never_leave"),("fi","filter_partial"),("ch","const_haircut")): q0,s0=U_["size"][i],U_.slope[i]; G[f"A{k}_s"]=v(100*s0,0)+r"\%"; G[f"A{k}_m"]=v(q0*s0*s0/2); G[f"A{k}_b"]=v(100*(s0-.5)/(s0*s0/2),0)
    G["Xnl_s"]=v(100*X_.slope["never_leave"],0)+r"\%"; x=np.linspace(.555,1.12,30); G["ISOp"]=co(x,50/(x-.5)); x=np.linspace(.3,.447,15); G["ISOn"]=co(x,50/(.5-x))
    lab_=[("never_leave","Never leave","right",U_),("raw_is","In-sample","left",U_),("trail60","Trailing mean","left",U_),("const_haircut","Haircut","above",U_),("one_shot","One-shot","below",U_),("filter_partial","Filter, schedule","below",U_),("schedule_full","","below",U_),("never_leave","Never leave","right",X_),("trail60","Trailing mean","above",X_)]
    G["ANl"]="\n".join(f"\\node[{p},font=\\scriptsize,inner sep=4pt] at (axis cs:{T_.slope[i]:.3f},{T_['size'][i]:.0f}) {{{n}}};" for i,n,p,T_ in lab_ if n)
    c=pd.read_csv(R+"x13_concentration.csv").iloc[0]; G["W09"]=["","one","two","three","four","five","six","seven","eight","nine","ten"][int(c.worst_in_2008_09)]; G["CNw"],G["CNb"]=v(c.without_worst12),v(c.without_best12); r9=float(G["CD90"]); G["KP90"]=v(np.floor(100*(1-C_(r9)/r9)),0)
    # insurance
    t=pd.read_csv(R+"x12_theory.csv"); G["INf"]=co(t.f,t["filter"]/1.87); z=np.geomspace(.24,8,24); G["INs"]=co(z,1-2/(1+z)+1/(2*z)); G["IN25"]=v(100*t[t.f==.25]["filter"].iloc[0]/1.87,0)
    for a,fn in (("U","op"),("X","jkp_world_ex_us")):
        o=pd.read_csv(R+f"x12_insure_{fn}.csv"); b=o[o.f==1].iloc[0]; G[f"I{a}f"]=co(o.f,o["filter"]-b["filter"]); G[f"I{a}s"]=co(o.f,o["schedule"]-b["schedule"]); e=o.iloc[0]; G[f"I{a}d"],G[f"I{a}dl"],G[f"I{a}dh"]=f(e.dgap),f(e.dlo),f(e.dhi); G[f"I{a}8"],G[f"I{a}8l"],G[f"I{a}8h"]=[v(o.iloc[-1][k]) for k in ("gap","lo","hi")]
        if a=="U": G["IUlo"],G["IUhi"],G["IUss"]=v(o["filter"].min()),v(o["filter"].max()),v(o["schedule"].min())
    q_=pd.read_csv(R+"x11_regret.csv")
    for a,r in (("G",1.87),("H",10.)):
        for b,fl in zip("abcde",(.25,.5,1,2,4)): k=q_[(q_.rho==r)&(q_.fl==fl)]; G["R"+a+b]=co(k.fd,k.loss)
    k=q_[(q_.rho==1.87)&(q_.fd==1)].set_index("fl").loss; G["RG2"]=v(np.ceil(100*(max(k[.5],k[2])/C(1.87)-1)),0)
    # leave one out
    if os.path.exists(R+"x6_loo.csv"):
        o=pd.read_csv(R+"x6_loo.csv"); n=o.iloc[0]; d=o.iloc[1:]; o=pd.concat([d.iloc[::-1],o.iloc[[0]]]); assert len(o)==15; G["LOL"]=",".join("{"+("None" if k=="none" else k[0].upper()+k[1:].replace("alt","(other)").replace("&",r"\&"))+f" ({m})"+"}" for k,m in zip(o.dropped,o.n))
        G["LOL"]=G["LOL"].replace("{None (0)}","{None}"); y=range(1,16); eb=lambda a,l,h:" ".join(f"({p:.2f},{i}) += ({q-p:.2f},0) -= ({p-r:.2f},0)" for i,p,r,q in zip(y,o[a],o[l],o[h])); G["LON"]=eb("gnever","nlo","nhi"); G["LOG"]=eb("gsched","slo","shi")
        assert (o.nlo>0).all() and (o.slo<0).all() and (o.shi>0).all(); 
        for k,c_,dd in (("r","rho",1),("s","slope",2),("n","gnever",0),("g","gsched",1)): G[f"LO{k}0"],G[f"LO{k}1"]=f(d[c_].min(),dd),f(d[c_].max(),dd)
