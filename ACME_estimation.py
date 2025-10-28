# -*- coding: utf-8 -*-
"""
Python function to run the ACM ATS model calibration with regularisation and flexible probabilities.
Input is a TxN matrix of yields, outputs TxN matrix of term premia.

Script is based off PricingTermStructure.ipynb by miabrahams - https://github.com/miabrahams/PricingTermStructure/blob/master/PricingTermStructure.ipynb

Updated on 29 April 2024 for use with the FI portfolio optimiser

@author: Luke van Schaik - lukev@peresec.com
"""

import numpy as np
from numpy import newaxis
from numpy.linalg import inv
from sklearn.preprocessing import StandardScaler

def ACME_estimation(yields,K,halflife,mod_options):
    
    T = yields.shape[0] - 1  # Number of observations
    N = yields.shape[1]     # max maturity of yield curve
    yld_step = 6            # step between yld points when computing PCs
    
    # Options for model modifications
    wts = mod_options[0]
    ridge = mod_options[1]
    # Use excess returns at these maturities to estimate excess return loadings
    rx_mats = (6, 18, 24, 36, 48, 60, 84, 120, 180, 240, 360) 
    
    # Helper functions
    def vec(x):
        return np.reshape(x, (-1, 1))
    def vec_quad_form(x):
        return vec(np.outer(x, x))
    
    
    # Set up exponentially-weighted flexible probabilities matrix
    if wts == 1:
        p = np.exp(-np.log(2)/halflife*(T-np.linspace(0,T,num=T)))
        p = p/sum(p)
        w = np.multiply(np.divide(1,p),np.identity(T))
    elif wts == 0:
        w = np.identity(T)
    else:
        raise Exception('Invalid input for dynamic weights "mod_options" array. All elements should be 0 or 1.')  
    
    # Compute log excess returns from continuously compounded yields
    ttm = np.arange(1.0, N+1)[newaxis, :] / 12.0
    logPrices = -yields*ttm
    rf = -logPrices[:-1, [0]].T
    rx = logPrices[1:, :-1] - logPrices[:-1, 1:] - rf.T
    
    # Extract principal components
    YieldDiffs = np.diff(yields[:,0::yld_step],axis=0)
    #YieldDiffs = yields[:,0::yld_step]
    YieldCov = np.cov(YieldDiffs.T,aweights=p)
    [eigenvalues, eigenvectors] = np.linalg.eigh(YieldCov)      # eigh since covariance matrix is Hermitian
    yieldPCs = YieldDiffs @ eigenvectors
    yieldPCs = yieldPCs[:,-1:0:-1]
    var_X = np.var(yieldPCs[:,0:K],axis=0)
    X = np.concatenate((np.zeros((K,1)),np.cumsum(yieldPCs[:, 0:K].T,axis=1)),axis=1)
    #X = yieldPCs[:,0:K].T
    
    
    # Step (1) of the three-step procedure: estimate VAR(1) for the time series of pricing factors - includes optimised ridge regularisation
    
    Y_1 = np.transpose(X[:, 1:])  #X_t+1. Left hand side of VAR.
    X_1 = np.transpose(np.vstack((np.ones((1, T)), X[:, 0:-1]))) #X_t and a constant.
    
    if ridge == 1:
        min_obj1 = 99999
        r1_range = 10**np.linspace(-5,2,num=14)
        for r1 in r1_range:     # grid search for optimal ridge constant
            var_coeffs_i = inv(X_1.T @ inv(w) @ X_1 + r1*np.identity(K+1))\
                @ X_1.T @ inv(w) @ Y_1
            Phi = var_coeffs_i[1:,:].T
            err1 = Y_1 - X_1 @ var_coeffs_i
            SSE1 = np.mean(np.sum(np.power(err1,2),1))
            obj1 = SSE1 + 1000*np.sum(np.diag(np.diag(Phi[Phi>=1])))**2
            if obj1 < min_obj1:
                min_obj1 = obj1
                r1_opt = r1
        # estimate parameters with optimal ridge regression
        var_coeffs = inv(X_1.T @ inv(w) @ X_1\
                                     +r1_opt*np.identity(K+1)) @ X_1.T @ inv(w) @ Y_1
    elif ridge == 0:
        var_coeffs = inv(X_1.T @ inv(w) @ X_1) @ X_1.T @ inv(w) @ Y_1
    else:
        raise Exception('Invalid input for ridge regressions in "mod_options" array. All elements should be 0 or 1.')
    
    mu = np.zeros([K,1])
    mu[:,0] = var_coeffs[0,:].T
    Phi = var_coeffs[1:,:].T
    
    v = (Y_1 - X_1 @ var_coeffs).T
    Sigma = v @ v.T / T
        
    
    # Step (2) of the three-step procedure: regress log excess returns on the factors.
    selected_rx = rx[:, [x - 2 for x in rx_mats if x <=N]].T  # Offset by 2 since index 0 is excess return on a 2m bond
    Z = np.vstack((np.ones((1, T)), v, X[:, 0:-1]))  #Innovations and lagged X

    if ridge == 1:
        min_obj2 = 99999
        r2_range = 10**np.linspace(-5,2,num=14)
        for r2 in r2_range:
            abc_i = selected_rx @ inv(w) @ Z.T @ inv(Z @ inv(w) @ Z.T + r2 * np.identity(2*K+1))
            err2 = selected_rx - abc_i @ Z
            SSE2 = sum(sum(np.power(err2,2)))
            if SSE2 < min_obj2:
                r2_opt = r2
                min_obj2 = SSE2
    else:
        r2_opt = 0
    
    abc = selected_rx @ inv(w) @ Z.T @ inv(Z @ inv(w) @ Z.T + r2_opt * np.identity(2*K+1))
    E = selected_rx - abc @ Z
    sigmasq_ret = np.sum(E * E) / E.size
    
    a = abc[:, [0]]
    beta = abc[:, 1:K+1].T
    c = abc[:, K+1:]
    
    
    # Step (3) of the three-step procedure: Run cross-sectional regressions
    BStar = np.squeeze(np.apply_along_axis(vec_quad_form, 1, beta.T))
    lambda0 = np.linalg.pinv(beta.T) @ (a + 1/2 * (BStar @ vec(Sigma) + sigmasq_ret))
    # ridge regression for lambda_1 and (Phi-lambda_1)
    if ridge == 1:
        min_obj3 = 99999
        r3_range = 10**np.linspace(-5,2,num=14)
        for r3 in r3_range:     # grid search for optimal ridge constant
            lambda_1_i = inv(beta @ beta.T + r3 * np.identity(K)) @ beta @ c
            eigvals, eigvecs = np.linalg.eig(Phi - lambda_1_i)
            abs_eigvals =  np.absolute(eigvals)
            err3 = c - beta.T @ lambda_1_i
            SSE3 = sum(sum(np.power(err3,2)))
            obj3 = SSE3 + 1000*sum(abs_eigvals[abs_eigvals>=1])
            if obj3 < min_obj3:
                min_obj3 = obj3
                r3_opt = r3
        # estimate parameters with optimal ridge regression
        lambda_1 = inv(beta @ beta.T + r3_opt * np.identity(K)) @ beta @ c
    else:
        lambda_1 = inv(beta @ beta.T) @ beta @ c
    
    
    # Run bond pricing recursions
    A = np.zeros((1, N))
    A_rn = np.zeros((1, N))
    B = np.zeros((K, N))
    B_rn = np.zeros((K, N))
    
    R3 = np.vstack((np.ones((1, T)), X[:, 0:-1])).T
    delta = inv(R3.T @ R3) @ R3.T @ rf.T
    delta0 = delta[0]
    delta1 = delta[1:,0]
    
    A[0, 0] = - delta0
    A_rn[0,0] = - delta0
    B[:, 0] = - delta1
    B_rn[:,0] = - delta1
    
    for i in range(0, N - 1):
        A[0, i+1] = A[0, i] + B[:, i].T @ (mu - lambda0) + 1/2 * (B[:, i].T @ Sigma @ B[:, i] + sigmasq_ret) - delta0
        B[:, i+1] = (B[:, i].T @ (Phi - lambda_1) - delta1.T).T
        B_rn[:, i+1] = (B_rn[:, i].T @ Phi - delta1.T).T
        A_rn[0, i+1] = A_rn[0, i] + B_rn[:, i].T @ mu + 1/2 * (B_rn[:, i].T @ Sigma @ B_rn[:, i] + sigmasq_ret) - delta0
        
        
    # Construct fitted & risk-neutral yields
    yields_fitted = - (A.T + B.T @ X).T / ttm
    yields_rn = - (A_rn.T + B_rn.T @ X).T / ttm
    term_premium = yields_fitted - yields_rn
    
    return yields_fitted, yields_rn, term_premium, A, B, X, mu, Phi, v, var_X