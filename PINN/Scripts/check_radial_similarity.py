from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

DATA_PATH = Path('/mnt/d/Program Files/CFD_Project_V2/CFD_Project/CERTEC_04_D3/steady_plume_3d.npz')
X_BOUNDS = (-4.0, 5.2)
Y_BOUNDS = (-4.0, 4.0)
Z_BOUNDS = (8.0, 12.0)
Z_REF = 10.0
Z_VIRTUAL = 0.0
XC, YC = 0.067, 0.0  # Estimated from the noisy drone sweep
N_RADIAL = 100
N_ANGLES = 72

with np.load(DATA_PATH) as d:
    x, y, z = (d[k].astype(float) for k in ('x', 'y', 'z'))
    masks = [(a >= lo) & (a <= hi) for a, (lo, hi) in zip((x, y, z), (X_BOUNDS, Y_BOUNDS, Z_BOUNDS))]
    sl = np.ix_(*masks)
    x, y, z = (a[m] for a, m in zip((x, y, z), masks))
    T_inf = float(d['T_inf'])
    T = d['TEMPERATURE'][sl].astype(float) + 273.15 - T_inf
    W = d['W_VELOCITY'][sl].astype(float)

if not z[0] <= Z_REF <= z[-1] or Z_VIRTUAL >= z[0]:
    raise ValueError('Invalid reference altitude or virtual origin.')
edge = min(XC-x[0], x[-1]-XC, YC-y[0], y[-1]-YC)
if edge <= 0:
    raise ValueError('Plume center must be inside the domain.')
# Common dimensionless radius, valid at every altitude and angle.
eta = np.linspace(0, 0.98*edge/(z[-1]-Z_VIRTUAL), N_RADIAL)
angles = np.linspace(0, 2*np.pi, N_ANGLES, endpoint=False)
levels = np.unique(np.r_[np.linspace(z[0], z[-1], 5), Z_REF])

def profiles(field):
    interp = RegularGridInterpolator((x, y, z), field, bounds_error=True)
    def sample(h):
        r = eta[:, None]*(h-Z_VIRTUAL)
        xx = XC + r*np.cos(angles)[None, :]
        yy = YC + r*np.sin(angles)[None, :]
        return interp(np.stack([xx, yy, np.full_like(xx, h)], axis=-1))
    return sample

sample_T, sample_W = profiles(T), profiles(W)
ref_T, ref_W = sample_T(Z_REF), sample_W(Z_REF)
fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
print('\n=== RADIAL SIMILARITY DIAGNOSTIC ===')
print(f'Center: ({XC:.3f}, {YC:.3f}) m; reference altitude: {Z_REF:.2f} m')
print(f'Virtual origin: {Z_VIRTUAL:.2f} m; common eta range: 0 to {eta[-1]:.3f}')
print('Errors use radial-area weighting (eta); normalized by RMS reference profile.')
print('\n z [m] | T scaling error | w scaling error | T angular error | w angular error')
print('-'*83)

def rms(a):
    # a has radial dimension first and optional angular dimension second
    a2 = a*a if a.ndim == 1 else np.mean(a*a, axis=1)
    return np.sqrt(np.sum(eta*a2)/np.sum(eta))

for h in levels:
    s = (h-Z_VIRTUAL)/(Z_REF-Z_VIRTUAL)
    errors = []
    angular = []
    for j, (sample, ref, exponent) in enumerate([(sample_T, ref_T, 5/3), (sample_W, ref_W, 1/3)]):
        actual = sample(h)
        scaled = actual*s**exponent
        mean = scaled.mean(axis=1)
        target = ref.mean(axis=1)
        denom = max(rms(target), 1e-12)
        errors.append(100*rms(mean-target)/denom)
        angular.append(100*rms(scaled-mean[:, None])/denom)
        axes[0,j].plot(eta, actual.mean(axis=1), label=f'{h:.2f} m')
        axes[1,j].plot(eta, mean, label=f'{h:.2f} m')
    print(f'{h:6.2f} | {errors[0]:14.2f}% | {errors[1]:14.2f}% | {angular[0]:14.2f}% | {angular[1]:14.2f}%')

for j, (name, unit, ref) in enumerate([('Temperature excess', 'K', ref_T), ('Vertical velocity', 'm/s', ref_W)]):
    axes[0,j].set_title(name + ': unscaled')
    axes[1,j].set_title(name + ': similarity-scaled')
    axes[1,j].plot(eta, ref.mean(axis=1), 'k--', lw=2, label='10 m reference')
    for ax in axes[:,j]:
        ax.set_xlabel('Dimensionless radius, r/(z-z0)')
        ax.set_ylabel(f'{name} [{unit}]')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

out = DATA_PATH.parent / 'radial_similarity_diagnostic.png'
fig.savefig(out, dpi=150)
plt.close(fig)
print(f'\nSaved diagnostic plot to:\n{out}')
