import numpy as np
def burnback_analysis(params):
    #fixed parameters
    R = 60
    L = 850
    #design variables
    wf,r1,r2,N,eta_deg,epsilon = params
    eta = np.deg2rad(eta_deg)
    e1 = wf*R
    pi_by_N = np.pi / N
    psi = pi_by_N * epsilon
    
    l = R - e1 - r1
    e_star = (l * np.sin(psi) / np.cos(eta)) - r1
    Rm = np.sqrt(R**2 + l**2 - 2 * R * l * np.cos(psi))
    
    zeta = np.pi/2 - eta

    #descritization
    n = 1000
    dw = (Rm-r1)/n
    wx = np.zeros(n)
    Ab = np.zeros(n)

    #burnback loop

    for i in range(n):
        wx[i] = (i+1) * dw
        
        if wx[i] < r2:
            S = 2*N * (
                (l+r1+wx[i])*(1-epsilon)*pi_by_N +
                (r1+wx[i])*(psi + np.pi/2 - eta) +
                l*(np.sin(psi))/np.sin(eta) -
                (r1)/np.tan(eta) -
                r2*np.tan(zeta) +
                (r2 - wx[i])*(zeta)
            )
        
        elif (wx[i] > r2) and (wx[i] < e_star):
            S = 2*N * (
                (l+r1+wx[i])*(1-epsilon)*pi_by_N +
                (r1+wx[i])*(psi + np.pi/2 - eta) +
                l*(np.sin(psi))/np.sin(eta) -
                (r1+wx[i])/np.tan(eta)
            )
        
        elif (wx[i] > e_star) and (wx[i] < e1):
            S = 2*N * (
                l*(1-epsilon)*pi_by_N +
                (r1+wx[i])*(pi_by_N + np.arcsin((l/(wx[i]+r1))*np.sin(psi)))
            )
        
        else:
            C = 1 + ((wx[i] + r1)/l)**2 - (R/l)**2
            D = 2*(wx[i]+r1)/l
            
            # safety clamp (important for acos domain)
            val1 = np.clip(C/D, -1.0, 1.0)
            val2 = np.clip(np.sin(psi)/((wx[i]+r1)/l), -1.0, 1.0)
            
            S = 2*N*(wx[i]+r1)*(
                np.arccos(val1) -
                np.arccos(val2) -
                np.pi/2 + psi
            )
        
        Ab[i] = S * L
    
    return wx, Ab
