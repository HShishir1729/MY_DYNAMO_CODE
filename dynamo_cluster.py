import numpy as np
from numba import njit, prange
import os

R_max = 20.0
h0 = 0.5
l = 0.1
t0 = 0.73
omega0 = 96.0 / t0
rw = 0.1
rD = 0.5
hD = 0.35
Uz_val = 0.3 * (t0/h0)

K = 2.0 * (h0 / l) ** 2
lam = h0 / R_max
Rm = 1e5

u_rms = 10.0
eta_t = (1 / 3) * u_rms * l

nr = 100
nphi = 60
ng = 3

r_phys = np.linspace(0.01, 1.0, nr)
phi = np.linspace(0, 2*np.pi, nphi, endpoint=False)

dr = r_phys[1] - r_phys[0]
dphi = phi[1] - phi[0]

Nr_tot = nr + 2*ng

r_full = np.zeros(Nr_tot)
r_full[ng:-ng] = r_phys

for j in range(ng):
    r_full[j] = r_phys[0] - dr*(ng-j)
    r_full[-j-1] = r_phys[-1] + dr*(j+1)

h_phys = hD * h0 * np.sqrt(1 + (r_full/rD)**2) 
h = h_phys / h0
omega_phys = omega0 / np.sqrt(1 + (r_full/rw)**2)
omega = omega_phys * t0 
G = -omega * (r_full/rw)**2 / (1 + (r_full/rw)**2)
alpha_phys = (l**2 * omega_phys) / h_phys
alpha_k = alpha_phys * (t0/h0)
#alpha_k = (l**2 * omega) / (h * eta_t) * (t0/h0)
B_eq = np.exp(-r_full)

D_profile = alpha_k * G * h**3
print("Min D =", np.min(D_profile), 
      "Max D =", np.max(D_profile))

Br = np.zeros((Nr_tot, nphi))
Bphi = np.zeros_like(Br)
am = np.zeros_like(Br)

np.random.seed(1)
Br[ng:-ng,:] = 0.01*np.random.randn(nr,nphi)

@njit(parallel=True, fastmath=True)
def get_rhs(Br, Bphi, am,
            r_full,
            h, omega, G, alpha_k, B_eq,
            dr, dphi):

    Nr_tot, nphi = Br.shape
    ng = 3

    rhs_Br = np.zeros_like(Br)
    rhs_Bphi = np.zeros_like(Bphi)
    rhs_am = np.zeros_like(am)

    for i in prange(ng, Nr_tot-ng):

        r = r_full[i]
        hi = h[i]
        Gi = G[i]
        omegai = omega[i]
        alpha_k_i = alpha_k[i]
        B_eq_i = B_eq[i]

        for j in range(nphi):

            # periodic indices
            jm1 = (j-1) % nphi
            jp1 = (j+1) % nphi
            jm2 = (j-2) % nphi
            jp2 = (j+2) % nphi
            jm3 = (j-3) % nphi
            jp3 = (j+3) % nphi

            dBr_dr = (-Br[i+3,j] +9*Br[i+2,j] -45*Br[i+1,j]
                      +45*Br[i-1,j] -9*Br[i-2,j] +Br[i-3,j])/(60*dr)

            d2Br_dr2 = (2*Br[i+3,j] -27*Br[i+2,j] +270*Br[i+1,j]
                        -490*Br[i,j] +270*Br[i-1,j]
                        -27*Br[i-2,j] +2*Br[i-3,j])/(180*dr**2)

            dphiBr = (-Br[i,jp3]+9*Br[i,jp2]-45*Br[i,jp1]
                      +45*Br[i,jm1]-9*Br[i,jm2]+Br[i,jm3])/(60*dphi)

            d2phiBr = (2*Br[i,jp3]-27*Br[i,jp2]+270*Br[i,jp1]
                       -490*Br[i,j]+270*Br[i,jm1]
                       -27*Br[i,jm2]+2*Br[i,jm3])/(180*dphi**2)


            dBphi_dr = (-Bphi[i+3,j] +9*Bphi[i+2,j] -45*Bphi[i+1,j]
                        +45*Bphi[i-1,j] -9*Bphi[i-2,j] +Bphi[i-3,j])/(60*dr)

            d2Bphi_dr2 = (2*Bphi[i+3,j] -27*Bphi[i+2,j] +270*Bphi[i+1,j]
                          -490*Bphi[i,j] +270*Bphi[i-1,j]
                          -27*Bphi[i-2,j] +2*Bphi[i-3,j])/(180*dr**2)

            dphiBphi = (-Bphi[i,jp3]+9*Bphi[i,jp2]-45*Bphi[i,jp1]
                        +45*Bphi[i,jm1]-9*Bphi[i,jm2]+Bphi[i,jm3])/(60*dphi)

            d2phiBphi = (2*Bphi[i,jp3]-27*Bphi[i,jp2]+270*Bphi[i,jp1]
                         -490*Bphi[i,j]+270*Bphi[i,jm1]
                         -27*Bphi[i,jm2]+2*Bphi[i,jm3])/(180*dphi**2)


            dam_dr = (-am[i+3,j] +9*am[i+2,j] -45*am[i+1,j]
                      +45*am[i-1,j] -9*am[i-2,j] +am[i-3,j])/(60*dr)

            d2am_dr2 = (2*am[i+3,j] -27*am[i+2,j] +270*am[i+1,j]
                        -490*am[i,j] +270*am[i-1,j]
                        -27*am[i-2,j] +2*am[i-3,j])/(180*dr**2)

            dphi_am = (-am[i,jp3]+9*am[i,jp2]-45*am[i,jp1]
                       +45*am[i,jm1]-9*am[i,jm2]+am[i,jm3])/(60*dphi)

            d2phi_am = (2*am[i,jp3]-27*am[i,jp2]+270*am[i,jp1]
                        -490*am[i,j]+270*am[i,jm1]
                        -27*am[i,jm2]+2*am[i,jm3])/(180*dphi**2)


            L_Br = d2Br_dr2 + dBr_dr/r - Br[i,j]/r**2 + d2phiBr/r**2
            L_Bphi = d2Bphi_dr2 + dBphi_dr/r - Bphi[i,j]/r**2 + d2phiBphi/r**2
            L_am = d2am_dr2 + dam_dr/r + d2phi_am/r**2

            alpha = alpha_k_i + am[i,j]

            D = alpha_k_i * Gi * hi**3
            sqrtD = np.sqrt(np.maximum(-D,0.0))


            rhs_Br[i,j] = (
                -(2/(np.pi*hi))*alpha*Bphi[i,j]
                - (np.pi**2/(4*hi**2))*Br[i,j]
                - (Uz_val/hi)*Br[i,j]
                + lam**2*(L_Br - 2*dphiBphi/r**2)
                - omegai*dphiBr
            )

            rhs_Bphi[i,j] = (
                Gi*Br[i,j]
                - (2/(np.pi*hi))*alpha*Br[i,j]
                - (np.pi**2/(4*hi**2))*Bphi[i,j]
                - (Uz_val/hi)*Bphi[i,j]
                + lam**2*(L_Bphi + 2*dphiBr/r**2)
                - omegai*dphiBphi
            )

            rhs_am[i,j] = (
                -K*( alpha*(Br[i,j]**2+Bphi[i,j]**2)/B_eq_i**2
                     + am[i,j]/Rm
                     + (3*sqrtD*Br[i,j]*Bphi[i,j])
                       /(8*np.sqrt(np.pi)*hi*B_eq_i**2)
                   )
                + (lam**2*L_am - np.pi**2*am[i,j]/(4*hi**2))
                - omegai*dphi_am
                - (Uz_val/hi)*am[i,j]
            )

    return rhs_Br, rhs_Bphi, rhs_am


cfl = 0.05
dt = cfl * min(dr**2, dphi / np.max(np.abs(omega)))
#dt = cfl * min(dr**2, dphi**2)

tmax_gyr = 15.0
tmax = tmax_gyr / t0

save_interval_gyr = 0.2
save_interval = save_interval_gyr / t0

next_save = 0.0

Br_list = []
Bphi_list = []
am_list = []
time_list = []

t = 0.0
step = 0

while t < tmax:

    k1_Br, k1_Bphi, k1_am = get_rhs(
        Br, Bphi, am,
        r_full,
        h, omega, G, alpha_k, B_eq,
        dr, dphi)

    k2_Br, k2_Bphi, k2_am = get_rhs(
        Br + 0.5*dt*k1_Br,
        Bphi + 0.5*dt*k1_Bphi,
        am + 0.5*dt*k1_am,
        r_full,
        h, omega, G, alpha_k, B_eq,
        dr, dphi)

    k3_Br, k3_Bphi, k3_am = get_rhs(
        Br - dt*k1_Br + 2*dt*k2_Br,
        Bphi - dt*k1_Bphi + 2*dt*k2_Bphi,
        am - dt*k1_am + 2*dt*k2_am,
        r_full,
        h, omega, G, alpha_k, B_eq,
        dr, dphi)

    Br += dt*(k1_Br + 4*k2_Br + k3_Br)/6
    Bphi += dt*(k1_Bphi + 4*k2_Bphi + k3_Bphi)/6
    am += dt*(k1_am + 4*k2_am + k3_am)/6

    # Zero ghost zones
    Br[:ng,:] = 0
    Br[-ng:,:] = 0
    Bphi[:ng,:] = 0
    Bphi[-ng:,:] = 0
    am[:ng,:] = 0
    am[-ng:,:] = 0

    t += dt
    step += 1

    if t >= next_save:

        print(f"Saving snapshot at t = {t*t0:.2f} Gyr")

        Br_list.append(Br[ng:-ng,:].copy())
        Bphi_list.append(Bphi[ng:-ng,:].copy())
        am_list.append(am[ng:-ng,:].copy())
        time_list.append(t*t0)

        next_save += save_interval

    if step % 200 == 0:
        print("Step", step,
              "t(Gyr)=", t*t0,
              "max|Br|=",
              np.max(np.abs(Br[ng:-ng,:])))


print("Converting lists to arrays...")

Br_array = np.array(Br_list)
Bphi_array = np.array(Bphi_list)
am_array = np.array(am_list)
time_array = np.array(time_list)

os.makedirs("output", exist_ok=True)

np.savez("/home/shishir/my_magnetizer/2D/output/dynamo_6th_order_15Gyr_snapshots_dim_corrected5.npz",
         Br=Br_array,
         Bphi=Bphi_array,
         am=am_array,
         times=time_array,
         r=r_phys,
         phi=phi)

print("DONE!!!")
