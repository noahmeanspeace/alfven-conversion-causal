"""Recompute the numerical tables, analytic certificate and all three figures."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import connection, model
from src.collocation_check import gauss_scatter, lead_mode
from src.crossover import central_perp_squared
from src.energy_ledger import energy_ledger, particle_loss, two_port_balance
from src.fluid_check import fluid_inner_error
from src.ode_solver import solve_slab
from src.response_certificate import enclosure


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def save(fig,dest,name):
    fig.savefig(dest/(name+".pdf"),bbox_inches="tight")
    fig.savefig(dest/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def topology(dest):
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.8),layout="constrained",sharey=True)
    r=np.linspace(-3.5,3.5,281)
    grid=r[None,:]+1j*r[:,None]
    for ax,z,title in zip(axes,[2,0,-2],
                          ["Evanescent side","Turning point","Propagating side"]):
        potential=grid**3/3-z*grid
        sector=np.cos(3*np.angle(grid))<0
        ax.contourf(r,r,sector,levels=[.5,1.5],colors=["#e6f0ef"])
        ax.contour(r,r,potential.imag,levels=[-8,-4,-1,0,1,4,8],
                   colors="#a0a7ad",linewidths=.55)
        if z>0:
            s=np.linspace(0,4,150)
            upper=np.sqrt(z+s*s/3)+1j*s
            ax.plot(-np.sqrt(z),0,marker="x",color="#727c82",ms=8)
            saddles=[np.sqrt(z)]
        elif z<0:
            s=np.linspace(.02,3.3,240)
            upper=np.sqrt(-z)*((s-1)*np.sqrt((s+2)/(3*s))+1j*s)
            saddles=[1j*np.sqrt(-z),-1j*np.sqrt(-z)]
        else:
            upper=np.linspace(0,5,110)*np.exp(1j*np.pi/3)
            saddles=[0]
        for path in [upper,upper.conj()[::-1]]:
            ax.plot(path.real,path.imag,color="#a53e2c",lw=2)
            inds=np.where((abs(path.real)<2.9)&(abs(path.imag)<2.9))[0]
            j=inds[int(len(inds)*.6)]
            ax.annotate("",(path[j+2].real,path[j+2].imag),(path[j].real,path[j].imag),
                        arrowprops=dict(arrowstyle="-|>",color="#a53e2c",mutation_scale=14))
        ax.scatter(np.real(saddles),np.imag(saddles),s=35,color="#173c4e",zorder=4)
        ax.set(xlim=(-3.2,3.2),ylim=(-3.2,3.2),aspect="equal",xlabel=r"$\mathrm{Re}\,p$",
               title=title+"   "+rf"$z={z}$")
    axes[0].set_ylabel(r"$\mathrm{Im}\,p$")
    fig.supxlabel("Red arrows follow the integration contour. Shading marks decay sectors at infinity.",size=10)
    save(fig,dest,"stokes_topology")


def panorama(dest,rows):
    fig,(a,b,c)=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    g=np.array([r["gap"] for r in rows])
    series=[("reflected_fast","Reflected fast","#244a70"),
            ("particle_loss","Electron work","#a2442c"),
            ("converted_right","Converted shear","#16756a")]
    for key,label,color in series:
        y=np.array([r[key] for r in rows])
        a.plot(g,100*y,color=color,lw=2,label=label)
        if key=="converted_right":
            b.semilogy(g,y,color=color,lw=2)
            b.plot(0,y[g==0][0],"o",color=color,ms=5)
    a.set(ylabel="Incident power (%)",title="Kinetic slab")
    b.set(ylabel="Fraction of incident power",title="Outgoing shear")
    a.legend(frameon=False,fontsize=8)
    for ax in [a,b]:
        ax.set_xlabel(r"Center gap $g=\delta(0)/d_{e0}^2$")
        ax.axvline(0,color="#666666",lw=.8,ls=":")
    gaps=np.r_[-np.geomspace(1e-5,.05,250)[::-1],0,np.geomspace(1e-5,.05,250)]
    for eta,color in [(1e-2,"#244a70"),(1e-3,"#95804c"),(1e-4,"#a2442c")]:
        c.plot(gaps,[central_perp_squared(g,1+1j*eta).real for g in gaps],
               label=rf"$\eta={eta:g}$",color=color)
    c.plot(0,-1,"o",color="#303436",ms=4)
    c.set(title="Fluid inverse dispersion",xlabel=r"Center gap $g$",
          ylabel=r"$\mathrm{Re}(d_{e0}^2 k_\perp^2)$")
    c.legend(frameon=False,fontsize=8,loc="lower left")
    save(fig,dest,"crossover_power")


def profiles(dest,solution):
    x=np.linspace(model.X_LEFT,model.X_RIGHT,1001)
    p=solution.profile(x)
    s=x/model.X_RIGHT
    ex=-model.K_T*p["v"][1]/p["a"]
    b=p["b"]
    et=b[0]*p["e"][1]-b[1]*p["e"][0]
    rows=[dict(x=xx,x_over_L=ss,E_x_abs=abs(normal),E_t_perp_abs=abs(trans),
               E_parallel_abs=abs(par),radial_flux=flux,electron_work_density=loss)
          for xx,ss,normal,trans,par,flux,loss in
          zip(x,s,ex,et,p["E_parallel"],p["flux"],p["loss_density"])]
    write_rows(dest/"center_profile.csv",rows)
    fig,(a,c)=plt.subplots(1,2,figsize=(9.4,3.8),layout="constrained")
    for y,label,color in [(ex,r"$|E_x|$","#23496f"),(et,r"$|E_{t,\perp}|$","#1c736a"),
                         (p["E_parallel"],r"$|E_\parallel|$","#ad4c34")]:
        a.semilogy(s,abs(y),label=label,color=color,lw=2)
    a.set(ylabel="Normalized electric field",title="Layer fields at zero fluid gap")
    a.legend(frameon=False,ncols=3,fontsize=9,loc="lower left")
    c.plot(s,p["flux"],lw=2,color="#23496f",label="Radial flux")
    c.plot(s,p["loss_density"]*model.X_RIGHT,lw=2,color="#ad4c34",label=r"Electron work per $x/L$")
    c.set(ylabel="In units of incident power",title="Radial energy balance")
    c.legend(frameon=False,fontsize=9)
    for ax in [a,c]:
        ax.axvline(0,ls=":",lw=.8,color="#777777")
        ax.set_xlabel(r"$x/L$")
    save(fig,dest,"layer_profile")


def main():
    dest=ROOT/"results"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    gaps=np.unique(np.round(np.r_[np.linspace(-.8,.8,41),np.linspace(.8,1,26),
                                    -.0001,-.000001,0,.000001,.0001],10))
    rows=[]
    for gap in gaps:
        sol=solve_slab(float(gap))
        row=dict(gap=float(gap),**energy_ledger(sol),nodes=len(sol.mesh),
                 collocation_rms_max=sol.max_rms_residual)
        for cells in (512,1024,2048,4096):
            independent=gauss_scatter(gap,cells)
            disagreement=max(abs(independent.reflected-row["reflected_fast"]),
                             abs(independent.converted-row["converted_right"]),
                             abs(independent.electron-row["particle_loss"]))
            if disagreement < 5e-11:
                break
        if disagreement >= 1e-10:
            raise ArithmeticError(f"independent power discrepancy at gap {gap}: {disagreement}")
        row.update(independent_cells=cells,independent_max_power_diff=disagreement)
        rows.append(row)
        if gap==0:
            center=sol
    write_rows(dest/"power_scan.csv",rows)
    write_json(dest/"response_certificate.json",enclosure())
    checks=[]
    for gap in [-.3,-.0001,0,.0001,.3,.9,1.]:
        sol=solve_slab(gap)
        l=energy_ledger(sol)
        for n in [128,256,512]:
            mesh=gauss_scatter(gap,n)
            primary=sol.state(mesh.x).T
            phase=np.vdot(sol.left.incident.state,lead_mode(model.X_LEFT,gap,0,1))
            phase/=abs(phase)
            err=np.max(abs(mesh.states-phase*primary),axis=0)/np.max(abs(primary),axis=0)
            checks.append(dict(gap=gap,cells=n,reflected_diff=abs(l["reflected_fast"]-mesh.reflected),
                               converted_diff=abs(l["converted_right"]-mesh.converted),
                               electron_diff=abs(l["particle_loss"]-mesh.electron),
                               field_component_scaled_max=float(err.max())))
    write_rows(dest/"grid_comparison.csv",checks)
    inner=[dict(gap=g,width=abs(g)*factor,max_field_error=fluid_inner_error(g,abs(g)*factor))
           for g in [-.3,.3,-.0001,.0001] for factor in [.0004,.0002,.0001]]
    write_rows(dest/"fluid_inner_convergence.csv",inner)
    with mp.workdps(65):
        contour_max=max(abs(connection.contour_ai(z,k,dps=55)/mp.airyai(z,k)-1)
                        for z in [-6,-.125,0,.125,12] for k in [0,1])
    center_l=energy_ledger(center)
    check=solve_slab(0.,tol=3e-9)
    reverse=solve_slab(0.,incident_port="right",tol=3e-9)
    scattering,work=two_port_balance(check,reverse)
    def complex_entries(matrix):
        return [[[entry.real,entry.imag] for entry in row] for row in matrix]
    write_json(dest/"center_two_port.json",dict(
        ports=["left fast","right inertial shear"],reference_planes=[model.X_LEFT,model.X_RIGHT],
        phase="Ey negative real for fast, positive real for shear; unit absolute normal flux",
        encoding="entries are [real, imaginary]; outgoing = S @ incoming",
        S=complex_entries(scattering),electron_work=complex_entries(work),
        matrix_balance_norm=float(np.linalg.norm(scattering.conj().T@scattering+work-np.eye(2))),
        right_incidence=energy_ledger(reverse)))
    write_json(dest/"validation.json",dict(
        scan_points=len(rows),center=center_l,
        max_scan_abs_balance=max(abs(row["residual"]) for row in rows),
        max_scan_independent_power_diff=max(row["independent_max_power_diff"] for row in rows),
        center_refinement_power_diff=max(abs(energy_ledger(check)[k]-center_l[k])
                            for k in ["reflected_fast","converted_right","particle_loss"]),
        center_external_quadrature_diff=abs(particle_loss(center,panels=64)-center_l["particle_loss"]),
        airy_55dps_max_relative_error=float(contour_max),
        comparison="Adaptive Lobatto with numerical lead eigenvectors versus fixed Gauss RK with Maxwell polarizations",
        interpretation="Numerical discrepancies are empirical. Only response_certificate.json encloses a physical coefficient rigorously."))
    topology(dest)
    panorama(dest,rows)
    profiles(dest,center)


if __name__=="__main__":
    main()

