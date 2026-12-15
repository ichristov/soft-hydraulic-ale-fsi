"""2D FSI runs of Fig. 5: Q against Cu for beta = 1e-4, n = 0.2 and 0.5, Lambda = 1e-5 to 1e-1.

Run from soft_microrheometry/ in the conda environment fenicsx:

    python fenicsx/run_fig5_sweeps.py all                 # every curve and the near-rigid checks, in parallel
    python fenicsx/run_fig5_sweeps.py curve <n> <Lambda>  # one curve
    python fenicsx/run_fig5_sweeps.py rigid <n>           # near-rigid check (E x 1e4) at the top Cu of the curves
    python fenicsx/run_fig5_sweeps.py combine             # write the CSVs from the runs

It writes data/fig5_fenicsx_beta1e-04_n0.2.csv and _n0.5.csv (same columns as the other FEniCSx CSVs in data/); the
runs of each curve are kept in not-ready-for-github/fig5_runs/ (not in the repository).

Solver: ALE-FSIx_2D_steady.ipynb at the root of the repository, run as in fenicsx/run_prf_rheometer.py (its
mesh_stiffness_factor = 1e-2*mu_s, as on main; the script checks it), in creeping flow (fluid density 0), as in the
reduced-order model.
Channel: h0 = 0.25 mm, l = 26 mm, a neo-Hookean wall of thickness b0 = 1.5 h0 with nu = 0.47, whose Winkler compliance
C = (1 - 2 nu) b0/[2 (1 - nu) G] sets Lambda = eta_0 C l/(lambda h0^2). Fluid: Carreau, eta_0 = 4.5 Pa s, lambda = 1000 s,
beta = 1e-4. Mesh: 4 elements per h0 (N = 4 l/h0), refined 3 times at the interface (the solver's default).
Points: 8 per curve, from Cu = 0.2 to the top of the curve in Fig. 5 (alpha = 1, or Q = 1e8 if that comes first), at
equal arc length along the reduced-order-model curve in the axes of Fig. 5 (log10 Cu over 6 decades, log10 Q over 11);
the points of the k-th Lambda (k = 0 to 4) start k/5 of a spacing later, so that the curves, which coincide at small Cu,
do not put their points on top of each other. Past alpha = 1, a few more points (PAST_ONE) show where the model departs;
the solver reaches alpha = 1.7 on every curve, but not alpha = 2.3 for n = 0.2, Lambda = 1e-2 (the fluid mesh folds,
smallest det F 0.08). Each curve is one continuation in Cu, from the previous point, in steps of
at most a factor of 2, halved in log Cu after a failed Newton solve.
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))               # soft_microrheometry/fenicsx
FOLDER = os.path.dirname(HERE)                                  # soft_microrheometry
REPO = os.path.dirname(FOLDER)
SOLVER = os.path.join(REPO, 'ALE-FSIx_2D_steady.ipynb')
NOTEBOOK = os.path.join(FOLDER, 'soft_microrheometry.ipynb')
RUNS = os.path.join(REPO, 'not-ready-for-github', 'fig5_runs')
OUTPUT = os.path.join(FOLDER, 'data', 'fig5_fenicsx_beta1e-04_n{n}.csv')

H0, ELL, B0, NU_S = 0.25e-3, 26e-3, 1.5*0.25e-3, 0.47
ETA_0, LAM, BETA = 4.5, 1000.0, 1e-4
RHO = 0.0                                                       # creeping flow, as the reduced-order model
N_PER_H0 = 4
NS, LAMBDAS = [0.2, 0.5], [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
POINTS, CU_MIN, Q_TOP = 8, 0.2, 1e8
PAST_ONE = {1e-2: [1.7], 1e-1: [1.35, 1.7]}                    # alpha of the points past alpha = 1
DP_PER_CU = ETA_0*ELL/(LAM*H0)                                  # Cu = lambda dp h0/(eta_0 l)


def notebook_cells(path):
    return [''.join(c['source']) for c in json.load(open(path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']


# --- the notebook: reduced-order model for a Carreau fluid
model = {}
for src in notebook_cells(NOTEBOOK):
    if src.startswith(('# numerics', 'def carreau_channel_exact', '# Gauss-Legendre nodes and weights for integrals over p/dp',
                       'def flow_rate_linear')):
        exec(src, model)
    if src.startswith('class CarreauChannel'):
        exec(src.split('\nrigid_channel = CarreauChannel')[0], model)
flow_rate_linear = model['flow_rate_linear']
RIGID_CHANNELS = {n: model['CarreauChannel'](n, BETA) for n in NS}


def model_Q(Cu, Lam, n):
    return flow_rate_linear(Cu, Lam*Cu, RIGID_CHANNELS[n])


def compliance(Lam):
    return Lam*LAM*H0**2/(ETA_0*ELL)


def young_modulus(Lam):
    G = (1 - 2*NU_S)*B0/(2*(1 - NU_S)*compliance(Lam))
    return 2*(1 + NU_S)*G


def targets(n, Lam):
    """The 8 Cu of a curve: equal arc length along the model curve in the axes of Fig. 5, staggered by Lambda; then PAST_ONE."""
    from scipy.optimize import brentq
    top = 1/Lam
    if model_Q(top, Lam, n) > Q_TOP:
        top = np.exp(brentq(lambda x: np.log(model_Q(np.exp(x), Lam, n)/Q_TOP), np.log(CU_MIN), np.log(top), xtol=1e-10))
    Cu = np.exp(np.linspace(np.log(CU_MIN), np.log(top), 600))
    Q = np.array([model_Q(c, Lam, n) for c in Cu])
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(np.log10(Cu))/6, np.diff(np.log10(Q))/11))])
    k = LAMBDAS.index(Lam)/len(LAMBDAS)
    arc = s[-1]*(np.arange(POINTS) + k)/(POINTS - 1 + k)
    return [float(x) for x in np.exp(np.interp(arc, s, np.log(Cu)))] + [a/Lam for a in PAST_ONE.get(Lam, [])]


# --- the solver
OVERRIDES = {
    '# Channel/wall dimensions': (f'h0 = {H0}\nb0 = {B0}\nl = {ELL}\nN = {int(round(N_PER_H0*ELL/H0))}\n'
                                  'SOLID_TOP = h0 + b0\nSOLID_BOTTOM = h0\nd_tol = h0*1e-8\n'),
    '# Elasticity model for real solid': ('E_s = {E!r}\nnu_s = {nu}\nmu_s_val = E_s/(2*(1 + nu_s))\nK_val = E_s/(3*(1 - 2*nu_s))\n'
                                          f'rho_f_val = {RHO}\neta_f_0_val = {ETA_0}\neta_f_inf_val = {BETA}*eta_f_0_val\n'
                                          'n_val = {n}\n'
                                          f'lam_r_val = {LAM}\nm_plaw_val = eta_f_0_val*lam_r_val**(n_val - 1)\n'),
    '# Steady pressure BC magnitude': 'p_amp_val = {dp!r}\nFLOW_OR_PRESSURE = "PRESSURE"\nload_factors = [1.0]\n',
}


def build(E, n, dp0, folder):
    """Run the solver's cells up to the nonlinear problem; returns their namespace."""
    g = {'__name__': '__main__'}
    sys.path.insert(0, REPO)                                    # build_gmsh_x
    found = set()
    for src in notebook_cells(SOLVER):
        if 'plt.' in src:
            continue                                            # figures
        if 'DataFolder =' in src:
            src = f'DataFolder = {folder + os.sep!r}\n'
        if 'mesh_stiffness_factor = Constant(' in src:
            assert 'mesh_stiffness_factor = Constant(mesh, 1e-2 * mu_s_val)' in src, 'the solver needs the mesh-stiffness fix of main'
            found.add('mesh')
        src = '\n'.join(('# ' + s) if s.lstrip().startswith(('%', '!')) else s for s in src.split('\n'))
        exec(compile(src, 'solver cell', 'exec'), g)
        for key, extra in OVERRIDES.items():
            if src.startswith(key):
                exec(extra.format(E=E, nu=NU_S, n=n, dp=dp0), g)
                found.add(key)
        if src.startswith('problem = NonlinearProblem('):
            break
    assert len(found) == 4, found
    return g


def continuation(E, n, Cus, label):
    """Cu in increasing order, each from the previous solution; returns one record per Cu."""
    from dolfinx.fem import assemble_scalar, form, Expression, Function
    from ufl import dot, inv, det
    out = []
    with tempfile.TemporaryDirectory() as folder:
        t0 = time.time()
        g = build(E, n, Cus[0]*DP_PER_CU, folder)
        z, problem, p_amp, snes = g['z'], g['problem'], g['p_amp'], g['problem'].solver
        F = g['I'] + g['grad_y'](z.sub(2))
        flux = form(-dot(z.sub(0), det(F)*inv(F.T)*g['n_y'])*g['ds'](g['INFLOW']))
        detF, fluid = Function(g['V0']), g['cell_tags'].find(g['FLUID_FLAG'])
        detF_expr = Expression(det(F), g['V0'].element.interpolation_points)
        print(f'{label}: setup {time.time() - t0:.0f} s, {z.x.array.size} DOFs, C = {g["C_w"]:.6e} m/Pa', flush=True)
        Cu_done = None
        for target in Cus:
            t, steps, fails, its = time.time(), 0, 0, 0
            factor = 2.0
            while Cu_done is None or Cu_done < target*(1 - 1e-12):
                Cu_try = target if Cu_done is None else min(Cu_done*factor, target)
                p_amp.value = Cu_try*DP_PER_CU
                z_old = z.x.array.copy()
                problem.solve()
                its += snes.getIterationNumber()
                if snes.getConvergedReason() > 0 and np.all(np.isfinite(z.x.array)):
                    Cu_done, steps = Cu_try, steps + 1
                else:
                    z.x.array[:] = z_old
                    z.x.scatter_forward()
                    fails += 1
                    if Cu_done is None:
                        break                                   # the first point must converge from zero
                    factor = np.sqrt(factor)
                    if factor < 1 + 1e-4:
                        break
            converged = Cu_done is not None and abs(Cu_done - target) <= 1e-9*target
            q = float(assemble_scalar(flux)) if converged else float('nan')
            detF.interpolate(detF_expr)
            rec = dict(Cu=target, converged=converged, q=q, steps=steps, failed=fails, newton=its,
                       min_detF=float(detF.x.array[fluid].min()), seconds=time.time() - t, Cw=g['C_w'],
                       G=g['mu_s_val'], dofs=int(z.x.array.size), N=int(g['N']))
            out.append(rec)
            print(f'{label}: Cu = {target:.4g} converged {converged}, {steps} steps, {fails} failed, {its} Newton its, '
                  f'min det F {rec["min_detF"]:.3f}, {rec["seconds"]:.0f} s', flush=True)
            if not converged:
                break
    return out


def run_curve(n, Lam):
    os.makedirs(RUNS, exist_ok=True)
    out = continuation(young_modulus(Lam), n, targets(n, Lam), f'n={n} Lambda={Lam:g}')
    json.dump(out, open(os.path.join(RUNS, f'curve_n{n}_L{Lam:g}.json'), 'w'), indent=1)


def run_rigid(n):
    """Near-rigid wall (E of Lambda = 1e-5, x 1e4) at the top Cu of the curves of this n."""
    os.makedirs(RUNS, exist_ok=True)
    tops = sorted({targets(n, Lam)[POINTS - 1] for Lam in LAMBDAS})
    out = continuation(1e4*young_modulus(1e-5), n, tops, f'rigid n={n}')
    json.dump(out, open(os.path.join(RUNS, f'rigid_n{n}.json'), 'w'), indent=1)


def git(*args):
    return subprocess.run(['git', '-C', REPO, *args], capture_output=True, text=True).stdout.strip()


def combine():
    import dolfinx
    script = os.path.relpath(os.path.abspath(__file__), REPO)
    dirty = ' (uncommitted changes)' if git('status', '--porcelain', '--', script) else ''
    for n in NS:
        rigid = json.load(open(os.path.join(RUNS, f'rigid_n{n}.json')))
        rows, notes = [], []
        for Lam in LAMBDAS:
            for r in json.load(open(os.path.join(RUNS, f'curve_n{n}_L{Lam:g}.json'))):
                rows.append((Lam, r))
        checks = ', '.join(f'Cu = {r["Cu"]:.3g}: {LAM*r["q"]/H0**2/RIGID_CHANNELS[n].Q_of_Cu(r["Cu"]):.4f}' for r in rigid if r['converged'])
        worst = min(r['min_detF'] for _, r in rows if r['converged'])
        info = rows[0][1]
        with open(OUTPUT.format(n=n), 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'# Fig. 5 runs, beta = 1e-4, n = {n}; Cu spaced along the model curves, alpha <= 1 or Q <= 1e8; '
                    f'past alpha = 1: {PAST_ONE}\n')
            f.write(f'# source: soft_microrheometry/fenicsx/run_fig5_sweeps.py, commit {git("rev-parse", "--short", "HEAD")}{dirty}, '
                    f'{datetime.date.today().isoformat()}; DOLFINx {dolfinx.__version__}\n')
            f.write(f'# solver: ALE-FSIx_2D_steady.ipynb (blob {git("rev-parse", "--short", "HEAD:ALE-FSIx_2D_steady.ipynb")}), '
                    f'mesh_stiffness_factor = 1e-2*mu_s, rho_f = 0 (creeping flow); l = 26 mm, h0 = 0.25 mm, b0 = 1.5 h0, '
                    f'nu = 0.47, eta_0 = 4.5 Pa s, lambda = 1000 s\n')
            f.write(f'# mesh: {N_PER_H0} elements per h0 (N = {info["N"]}), {info["dofs"]} DOFs; near-rigid runs (E x 1e4), '
                    f'Q/Q_rigid at {checks}; smallest det F in the fluid {worst:.3f}\n')
            f.write('Lambda,Cu,alpha,dp_Pa,q_m2_per_s,Q,Q_reduced,Q_over_Q_reduced,Q_rigid,Q_over_Q_rigid,Cw_m_per_Pa,E_Pa,G_Pa,'
                    'converged,in_DFD_figure,file\n')
            for Lam, r in rows:
                Cu, dp = r['Cu'], r['Cu']*DP_PER_CU
                alpha = r['Cw']*dp/H0
                Q = LAM*r['q']/H0**2
                Q_red, Q_rig = model_Q(Cu, Lam, n), RIGID_CHANNELS[n].Q_of_Cu(Cu)
                f.write(f'{Lam:g},{Cu:.8g},{alpha:.8g},{dp:.8g},{r["q"]:.8g},{Q:.8g},{Q_red:.8g},{Q/Q_red:.8g},{Q_rig:.8g},'
                        f'{Q/Q_rig:.8g},{r["Cw"]:.8g},{young_modulus(Lam):.8g},{r["G"]:.8g},{int(r["converged"])},0,'
                        f'run_fig5_sweeps.py\n')
        print(f'wrote {os.path.relpath(OUTPUT.format(n=n), FOLDER)}')


def run_all():
    """Every curve and both near-rigid checks as separate processes; the first one compiles the forms alone."""
    os.makedirs(RUNS, exist_ok=True)
    jobs = [('rigid', str(n)) for n in NS] + [('curve', str(n), repr(Lam)) for n in NS for Lam in LAMBDAS]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    procs = []
    for i, job in enumerate(jobs):
        log = open(os.path.join(RUNS, '_'.join(job) + '.log'), 'w')
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), *job], stdout=log, stderr=subprocess.STDOUT,
                                      env=env, cwd=FOLDER))
        if i == 0:                                              # wait for the JIT compilation of the forms
            while procs[0].poll() is None and 'setup' not in open(log.name).read():
                time.sleep(2)
    codes = [p.wait() for p in procs]
    print('exit codes:', dict(zip([' '.join(j) for j in jobs], codes)))
    combine()


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'curve':
        run_curve(float(sys.argv[2]), float(sys.argv[3]))
    elif mode == 'rigid':
        run_rigid(float(sys.argv[2]))
    elif mode == 'combine':
        combine()
    elif mode == 'all':
        run_all()
