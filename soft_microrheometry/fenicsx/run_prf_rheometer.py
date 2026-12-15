"""2D FSI of the channel of the experiments of Chun et al. (2024) with the rheometer flow curve, for Fig. 4.

Run from soft_microrheometry/ in the conda environment fenicsx:

    python fenicsx/run_prf_rheometer.py

It writes data/PRF_channel_rheometer_flowcurve.csv (same columns as the other FEniCSx CSVs in data/).

Solver: the steady ALE-FSI solver ALE-FSIx_2D_steady.ipynb at the root of the repository; its code cells are run in
order up to the definition of the nonlinear problem, with the parameters below, and Newton is then continued in dp.
The solver's mesh_stiffness_factor must be 1e-2*mu_s (as on main; the script checks it): the fluid-domain mesh shares
the test function of the solid displacement (mesh_approach = "SPLIT"), so a mesh stiffness set in Pa would stiffen the
wall.

Channel: the 2D (plane-strain) analog of the channel of the experiments:
h0 = 0.25 mm, l = 26 mm, a neo-Hookean wall of thickness b0 = 1.5 h0 with nu = 0.47 and E = 666.48 Pa, whose
compliance C = (1 - 2 nu) b0/[2 (1 - nu) G] = 9.36e-8 m/Pa is the span-averaged compliance of the channel.
Fluid: the rheometer flow curve of the notebook (log eta linear in log rate between the data points, Newtonian below
the first point, the last power law beyond the last point); creeping flow (fluid density 0), as in the reduced-order
model.
Mesh: 4 elements per h0 (N = 4 l/h0), refined 3 times at the interface (the solver's default refinement).
A near-rigid run (E x 1e4) checks the resolution against the rigid-channel flow rate.
"""
import datetime
import json
import os
import re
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
OUTPUT = os.path.join(FOLDER, 'data', 'PRF_channel_rheometer_flowcurve.csv')

H0, ELL, B0, NU_S, E_S = 0.25e-3, 26e-3, 1.5*0.25e-3, 0.47, 666.48033
W, MLMIN = 5e-3, 1e-6/60
RHO = 0.0                                                       # creeping flow, as the reduced-order model
# dp (Pa): about equal arc length along the reduced-order-model curve of Fig. 4 in axes coordinates (q/10.5 mL/min,
# dp/4.5 kPa), up to dp = 2062 Pa (q = 10.3 mL/min, inside the axes, beyond the measurement at 10 mL/min), with one
# point on the bend (q = 0.18 mL/min) and the points within 0.25 mL/min of a measured flow rate moved to the midpoints
# 1.5, 2.5, 6.5, 7.5 mL/min; dp interpolated (PCHIP in log-log) in the q(dp) of earlier runs of this script, rounded to 1 Pa
DPS = [636.0, 768.0, 1116.0, 1301.0, 1456.0, 1559.0, 1650.0, 1768.0, 1854.0, 1942.0, 2003.0, 2062.0]
N_PER_H0 = 4


def notebook_cells(path):
    return [''.join(c['source']) for c in json.load(open(path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']


# --- the notebook: rheometer data and reduced-order model (rheometer flow curve)
model = {}
for src in notebook_cells(NOTEBOOK):
    if src.startswith(('# numerics', '# shear rate (1/s) and viscosity (Pa s)', 'def viscosity(',
                       '# Gauss-Legendre nodes and weights for integrals over p/dp', 'class TabulatedChannel',
                       'def flow_rate_linear')):
        exec(src, model)
RATE, ETA = model['rate_rheo'], model['eta_rheo']
ETA_0, LAM = model['eta_0'], model['lam']                       # scales of the dimensionless numbers (Carreau fit)
rigid_channel_rheo, flow_rate_linear = model['rigid_channel_rheo'], model['flow_rate_linear']
LR, LE = np.log(RATE), np.log(ETA)
SLOPE = np.diff(LE)/np.diff(LR)


def eta_rheometer(g):
    """UFL viscosity (Pa s) at the shear rate g (1/s): power law between the data points, as TabulatedChannel."""
    import ufl
    lg = ufl.ln(g)
    expr = ufl.exp(LE[-1] + SLOPE[-1]*(lg - LR[-1]))
    for i in range(len(LR) - 2, -1, -1):
        expr = ufl.conditional(ufl.lt(lg, LR[i + 1]), ufl.exp(LE[i] + SLOPE[i]*(lg - LR[i])), expr)
    return ufl.conditional(ufl.lt(lg, LR[0]), ETA[0], expr)


# --- the solver, with the parameters of this channel
OVERRIDES = {
    '# Channel/wall dimensions': (f'h0 = {H0}\nb0 = {B0}\nl = {ELL}\nN = {int(round(N_PER_H0*ELL/H0))}\n'
                                  'SOLID_TOP = h0 + b0\nSOLID_BOTTOM = h0\nd_tol = h0*1e-8\n'),
    '# Elasticity model for real solid': ('E_s = {E}\nnu_s = {nu}\nmu_s_val = E_s/(2*(1 + nu_s))\nK_val = E_s/(3*(1 - 2*nu_s))\n'
                                          f'rho_f_val = {RHO}\n'),
    '# Steady pressure BC magnitude': f'p_amp_val = {DPS[0]}\nFLOW_OR_PRESSURE = "PRESSURE"\nload_factors = [1.0]\n',
}
MU_EFF = re.compile(r'def mu_eff\(v_\):\n    return \(eta_f_inf.*?\n.*?\n', re.S)


def build(E_scale, folder):
    """Run the solver's cells; returns the namespace with the nonlinear problem."""
    g = {'__name__': '__main__', 'eta_rheometer': eta_rheometer}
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
        if 'def mu_eff(v_):' in src:
            assert len(MU_EFF.findall(src)) == 1
            src = MU_EFF.sub('def mu_eff(v_):\n    return eta_rheometer(gamma_dot(v_))\n', src)
            found.add('mu_eff')
        src = '\n'.join(('# ' + s) if s.lstrip().startswith(('%', '!')) else s for s in src.split('\n'))
        exec(compile(src, 'solver cell', 'exec'), g)
        for key, extra in OVERRIDES.items():
            if src.startswith(key):
                exec(extra.format(E=E_S*E_scale, nu=NU_S), g)
                found.add(key)
        if src.startswith('problem = NonlinearProblem('):
            break
    assert len(found) == 5, found
    return g


def sweep(E_scale, dps):
    """Continuation in dp; returns per dp: converged, q (m^2/s), Newton iterations, wall time."""
    from dolfinx.fem import assemble_scalar, form
    from ufl import dot, inv, det
    with tempfile.TemporaryDirectory() as folder:
        g = build(E_scale, folder)
        z, problem, p_amp = g['z'], g['problem'], g['p_amp']
        F = g['I'] + g['grad_y'](z.sub(2))
        flux = form(-dot(z.sub(0), det(F)*inv(F.T)*g['n_y'])*g['ds'](g['INFLOW']))
        info = dict(Cw=g['C_w'], G=g['mu_s_val'], dofs=z.x.array.size, N=g['N'])
        out, dp_done = [], 0.0
        for dp_target in dps:
            t0, its, step = time.time(), [], dp_target - dp_done
            while dp_done < dp_target*(1 - 1e-12) and step > 1e-6*dp_target:
                p_amp.value = min(dp_done + step, dp_target)
                z_old = z.x.array.copy()
                problem.solve()
                its.append(problem.solver.getIterationNumber())
                if problem.solver.getConvergedReason() > 0 and np.all(np.isfinite(z.x.array)):
                    dp_done, step = float(p_amp.value), 1.5*step
                else:
                    z.x.array[:] = z_old
                    z.x.scatter_forward()
                    step /= 2
            converged = abs(dp_done - dp_target) <= 1e-9*dp_target
            out.append((dp_target, converged, assemble_scalar(flux) if converged else np.nan, its, time.time() - t0))
            print(f'dp = {dp_target:6.0f} Pa: converged {converged}, Newton iterations {its}, {time.time() - t0:.0f} s',
                  flush=True)
            if not converged:
                break
    return out, info


def git(*args):
    return subprocess.run(['git', '-C', REPO, *args], capture_output=True, text=True).stdout.strip()


if __name__ == '__main__':
    import dolfinx
    start = time.time()
    print('near-rigid check (E x 1e4)')
    rigid, _ = sweep(1e4, DPS)
    dp_r, _, q_r, _, _ = rigid[-1]
    Cu_r = LAM*dp_r*H0/(ETA_0*ELL)
    rigid_ratio = LAM*q_r/H0**2/rigid_channel_rheo.Q_of_Cu(Cu_r)
    print(f'near-rigid, dp = {dp_r:.0f} Pa: Q/Q_rigid = {rigid_ratio:.5f}')
    print('channel of the experiments')
    runs, info = sweep(1.0, DPS)

    Lambda = ETA_0*info['Cw']*ELL/(LAM*H0**2)
    script = os.path.relpath(__file__, REPO)
    dirty = ' (uncommitted changes)' if git('status', '--porcelain', '--', script, os.path.relpath(SOLVER, REPO)) else ''
    with open(OUTPUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('# PRF channel, rheometer flow curve, span-averaged Cw; dp spaced along the model curve of Fig. 4, off the measured q\n')
        f.write(f'# source: {script}, commit {git("rev-parse", "--short", "HEAD")}{dirty}, '
                f'{datetime.date.today().isoformat()}; DOLFINx {dolfinx.__version__}\n')
        f.write(f'# solver: ALE-FSIx_2D_steady.ipynb (blob {git("rev-parse", "--short", "HEAD:ALE-FSIx_2D_steady.ipynb")}), '
                f'mesh_stiffness_factor = 1e-2*mu_s, rho_f = {RHO:g} (creeping flow)\n')
        f.write(f'# mesh: {N_PER_H0} elements per h0 (N = {info["N"]}), {info["dofs"]} DOFs; '
                f'near-rigid run (E x 1e4) at dp = {dp_r:.0f} Pa: Q/Q_rigid = {rigid_ratio:.5f}\n')
        f.write('Lambda,Cu,alpha,dp_Pa,q_m2_per_s,Q,Q_reduced,Q_over_Q_reduced,Q_rigid,Q_over_Q_rigid,Cw_m_per_Pa,E_Pa,G_Pa,'
                'converged,in_DFD_figure,q_mL_per_min_w5mm,file\n')
        for dp, converged, q, its, seconds in runs:
            Cu, alpha = LAM*dp*H0/(ETA_0*ELL), info['Cw']*dp/H0
            Q = LAM*q/H0**2
            Q_red, Q_rig = flow_rate_linear(Cu, alpha, rigid_channel_rheo), rigid_channel_rheo.Q_of_Cu(Cu)
            f.write(f'{Lambda:.8g},{Cu:.8g},{alpha:.8g},{dp:g},{q:.8g},{Q:.8g},{Q_red:.8g},{Q/Q_red:.8g},{Q_rig:.8g},'
                    f'{Q/Q_rig:.8g},{info["Cw"]:.8g},{E_S:.8g},{info["G"]:.8g},{int(converged)},0,{q*W/MLMIN:.8g},'
                    f'run_prf_rheometer.py\n')
    print(f'wrote {os.path.relpath(OUTPUT, FOLDER)} ({time.time() - start:.0f} s)')
