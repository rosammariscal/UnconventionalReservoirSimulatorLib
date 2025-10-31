# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 22:42:56 2020

@author: rosam
"""




import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
from matplotlib import gridspec

# from numba import jit
import numpy as np
import random as ran
import math as mt
import pandas as pd
from scipy import linalg



# @jit
def construccionMalla(wF, ye, rw, hF, theta, zref, xF): # Función para construcción de malla # 
    # Longitud de Celdas en y
    
    Half_wF = 0.5*wF
    dy_log = mt.log10(2*Half_wF) - mt.log10(Half_wF)
    wF_log = mt.log10(Half_wF)
    ye_log = mt.log10(ye)
    # nc_y = mt.floor(abs((ye_log - wF_log)/dy_log)) + 1
    # dy_log = (ye_log - wF_log)/nc_y
    
    yl_vec = np.arange(wF_log, (ye_log + dy_log), dy_log)
    yl_vec = np.concatenate([[0], 10**yl_vec]) # Coordenada y lados de celda
    # yl_vec[1] = Half_wF
    yl_vec[len(yl_vec) - 1] = ye
    nc_y = len(yl_vec) - 1
    
    yc_vec = np.zeros(nc_y) # Coordenada y centro de celda
    dyl_vec = np.zeros(nc_y) # delta_y entre lados de celdas
    dyc_vec = np.zeros(nc_y - 1) # delta_y entre centros de celdas
    for i in range(nc_y):
        
        yc_vec[i] = (yl_vec[i + 1] + yl_vec[i])/2
        dyl_vec[i] = yl_vec[i + 1] - yl_vec[i]
    
    for i in range(nc_y - 1):
        
        dyc_vec[i] = yc_vec[i + 1] - yc_vec[i]
    
    # Longitud de Celdas en z
    
    dz_log = mt.log10(2*rw) - mt.log10(rw)
    rw_log = mt.log10(rw)
    hF_log = mt.log10(hF)
    # nc_z = mt.floor(abs((hF_log - rw_log)/dz_log))
    # dz_log = (hF_log - rw_log)/nc_z
    
    zl_vec = np.arange(rw_log, (hF_log + dz_log), dz_log)
    zl_vec = 10**zl_vec
    # zl_vec[0] = rw
    zl_vec[len(zl_vec) - 1] = hF
    
    aux = np.zeros(1)
    aux[0] = - zl_vec[len(zl_vec) - 1]
    for i in range(1, len(zl_vec)):
        
        aux = np.append(aux, - zl_vec[len(zl_vec) - i - 1])
    
    zl_vec = np.concatenate([aux, [0], zl_vec]) # Coordenada z lados de celda
    # zl_vec = np.concatenate([[0], zl_vec])
    nc_z = len(zl_vec) - 1
    
    zc_vec = np.zeros(nc_z) # Coordenada z centro de celda
    dzl_vec = np.zeros(nc_z) # delta_z entre lados de celdas
    dzc_vec = np.zeros(nc_z - 1) # delta_z entre centros de celdas
    D_vec = zc_vec
    for i in range(nc_z):
        
        zc_vec[i] = (zl_vec[i + 1] + zl_vec[i])/2
        dzl_vec[i] = zl_vec[i + 1] - zl_vec[i]
        D_vec[i] = mt.cos(mt.radians(theta))*zc_vec[i] # Profundidad del centro de la celda # 
    
    D_vec = zref - D_vec 
    dD_vec = np.zeros(nc_z - 1) # delta_D entre centros de celdas
    for i in range(nc_z - 1):
        
        dzc_vec[i] = zc_vec[i + 1] - zc_vec[i]
        dD_vec[i] = abs(D_vec[i + 1] - D_vec[i])
    
    # Longitud de Celdas en x
    
    dx_log = mt.log10(2*rw) - mt.log10(rw)
    xF_log = mt.log10(xF)
    # nc_x = mt.floor(abs((xF_log - rw_log)/dx_log))
    # dx_log = (xF_log - rw_log)/nc_x
    
    xl_vec = np.arange(rw_log, (xF_log + 2*dx_log), dx_log)
    xl_vec = np.concatenate([[0], 10**xl_vec]) # Coordenada x lados de celda
    # xl_vec[1] = rw
    xl_vec[len(xl_vec) - 2] = xF
    xl_vec[len(xl_vec) - 1] = 10**(xF_log + dx_log)
    nc_x = len(xl_vec) - 1
    
    xc_vec = np.zeros(nc_x) # Coordenada x centro de celda
    dxl_vec = np.zeros(nc_x) # delta_x entre lados de celdas
    dxc_vec = np.zeros(nc_x - 1) # delta_x entre centros de celdas
    for i in range(nc_x):
        
        xc_vec[i] = (xl_vec[i + 1] + xl_vec[i])/2
        dxl_vec[i] = xl_vec[i + 1] - xl_vec[i]
    
    for i in range(nc_x - 1):
        
        dxc_vec[i] = xc_vec[i + 1] - xc_vec[i]
        
    # print(yc_vec)
    # print(len(dxl_vec))
    
    return nc_x, nc_y, nc_z, xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec

def CXYZtoCG(nc_xy, nc_x, valx, valy, valz): # Función de Número de Celda X, Y y Z a Número de Celda General
    
    return valx + valy*nc_x + valz*nc_xy

def CGtoCX(nc_x, val): # Función de Número de Celda General a Número de Celda en la cordenada X
    
    return val - nc_x*mt.floor(val/nc_x)

def CGtoCY(nc_xy, nc_x, val): # Función de Número de Celda General a Número de Celda en la cordenada Y
    
    return mt.floor((val - nc_xy*mt.floor(val/nc_xy))/nc_x)

def CGtoCZ(nc_xy, val): # Función de Número de Celda General a Número de Celda en la cordenada Z
    
    return mt.floor(val/nc_xy)

def vXme1(nc_x, val): # Vecino de la celda en la celda en la coordenada X, i - 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indx = CGtoCX(nc_x, val) - 1
        if indx == -1:
            
            aux = val
        else:
            
            aux = val - 1
    
    return aux

def vXma1(nc_x, val): # Vecino de la celda en la celda en la coordenada X, i + 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indx = CGtoCX(nc_x, val) + 1
        if indx > (nc_x - 1):
            
            aux = -1
        else:
            
            aux = val + 1
    
    return aux

def vYme1(nc_xy, nc_x, val): # Vecino de la celda en la celda en la coordenada Y, i - 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indy = CGtoCY(nc_xy, nc_x, val) - 1
        if indy == -1:
            
            aux = val
        else:
            
            aux = val - nc_x
    
    return aux

def vYma1(nc_xy, nc_x, nc_y, val): # Vecino de la celda en la celda en la coordenada Y, i + 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indy = CGtoCY(nc_xy, nc_x, val) + 1
        if indy > (nc_y - 1):
            
            aux = -1
        else:
            
            aux = val + nc_x
    
    return aux

def vZme1(nc_xy, val): # Vecino de la celda en la celda en la coordenada Z, i - 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indz = CGtoCZ(nc_xy, val) - 1
        if indz < 0:
            
            aux = -1
        else:
            
            aux = val - nc_xy
    
    return aux

def vZma1(nc_xy, nc_z, val): # Vecino de la celda en la celda en la coordenada Z, i + 1
    
    if val < 0:
        
        aux = -1
    else:
        
        indz = CGtoCZ(nc_xy, val) + 1
        if indz > (nc_z - 1):
            
            aux = -1
        else:
            
            aux = val + nc_xy
    
    return aux

def validacFH(celdasHF_vec, val): # Función con la que se valida si una celda pertenece a la zona de FH
    
    indi = np.where(celdasHF_vec == val) # regresa el indice
    indi = indi[0]
    if len(indi) != 0:
        
        aux = val
    else:
        
        aux = -1
    
    return aux

# @jit
def vectoresAuxiliaresMalla(xF, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec): # Función donde se construyen vectores auxiliares de vecinos y geométricos # 
    
    nc_xy = nc_x*nc_y
    nc_t = nc_x*nc_y*nc_z
    
    conta = 0
    celdasHF_vec = []
    r_mat = np.zeros((nc_x, nc_y, nc_z))
    ii_vec = np.zeros(1)
    jj_vec = np.zeros(1)
    kk_vec = np.zeros(1)
    ii_vec[0] = -1
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(nc_z):
                
                # print(i, j, k, conta, CXYZtoCG(nc_xy, nc_x, i, j, k))
                r_mat[i, j, k] = linalg.norm(np.array([xc_vec[i], yc_vec[j], zc_vec[k]]))
                if r_mat[i, j, k] < xF and j == 0:
                    
                    celdasHF_vec.append(CXYZtoCG(nc_xy, nc_x, i, j, k))
                if i > 0 and j > 1 and k > int(nc_z/2): # r_mat[i, j, k] < xF and 
                    
                    if ii_vec[0] == -1:
                        
                        ii_vec[0] = i
                        jj_vec[0] = j
                        kk_vec[0] = k
                    else:
                        
                        ii_vec = np.append(ii_vec, i)
                        jj_vec = np.append(jj_vec, j)
                        kk_vec = np.append(kk_vec, k)
                conta += 1
    
    celdasHF_vec.sort()
    celdasHF_vec = np.array(celdasHF_vec)
    # print(celdasHF_vec)
    
    vecinosHF_mat = np.zeros((len(celdasHF_vec), 7)) -1
    celdasVecinasHF_vec = []
    for i in range(len(celdasHF_vec)):
        
        vecinosHF_mat[i, 0] = celdasHF_vec[i]
        
        aux_2 = vXme1(nc_x, celdasHF_vec[i])
        if aux_2 > -1:
            
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 1] = -2
            else:
                
                vecinosHF_mat[i, 1] = aux_2
                celdasVecinasHF_vec.append(aux_2)
        
        aux_2 = vXma1(nc_x, celdasHF_vec[i])
        if aux_2 > -1:
            
            aux_2 = vXma1(nc_x, celdasHF_vec[i])
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 2] = -2
            else:
                
                vecinosHF_mat[i, 2] = aux_2
                celdasVecinasHF_vec.append(aux_2)
        
        aux_2 = vYme1(nc_xy, nc_x, celdasHF_vec[i])
        if aux_2 > -1:
            
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 3] = -2
            else:
                
                vecinosHF_mat[i, 3] = aux_2
                celdasVecinasHF_vec.append(aux_2)
        
        aux_2 = vYma1(nc_xy, nc_x, nc_y, celdasHF_vec[i])
        if aux_2 > -1:
            
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 4] = -2
            else:
                
                vecinosHF_mat[i, 4] = aux_2
                celdasVecinasHF_vec.append(aux_2)
        
        aux_2 = vZme1(nc_xy, celdasHF_vec[i])
        if aux_2 > -1:
            
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 5] = -2
            else:
                
                vecinosHF_mat[i, 5] = aux_2
                celdasVecinasHF_vec.append(aux_2)
        
        aux_2 = vZma1(nc_xy, nc_z, celdasHF_vec[i])
        if aux_2 > -1:
            
            indi = np.where(celdasHF_vec == aux_2) # regresa el indice
            indi = indi[0]
            if len(indi) != 0:
                
                vecinosHF_mat[i, 6] = -2
            else:
                
                vecinosHF_mat[i, 6] = aux_2
                celdasVecinasHF_vec.append(aux_2)
    
    # np.savetxt('rosa.csv', vecinosHF_mat, delimiter=',', fmt='%i')
    
    celdasVecinasHF_vec.sort()
    celdasVecinasHF_vec = np.array(celdasVecinasHF_vec)
    celdasVecinasHF_vec = np.unique(celdasVecinasHF_vec)
    
    celdasMatriz_vec = []
    aux_vec = np.concatenate((celdasHF_vec, celdasVecinasHF_vec))
    for i in range(nc_t):
        
        indi = np.where(aux_vec == i) # regresa el indice
        indi = indi[0]
        if len(indi) == 0:
            
            celdasMatriz_vec.append(i)
    
    celdasMatriz_vec = np.array(celdasMatriz_vec)
    
    Axy_vec = np.zeros(nc_t)
    Axz_vec = np.zeros(nc_t)
    Ayz_vec = np.zeros(nc_t)
    V_vec = np.zeros(nc_t)
    for i in range(nc_t): #1): #
        
        Axy_vec[i] = dxl_vec[CGtoCX(nc_x, i)]*dyl_vec[CGtoCY(nc_xy, nc_x, i)]
        Axz_vec[i] = dxl_vec[CGtoCX(nc_x, i)]*dzl_vec[CGtoCZ(nc_xy, i)]
        Ayz_vec[i] = dyl_vec[CGtoCY(nc_xy, nc_x, i)]*dzl_vec[CGtoCZ(nc_xy, i)]
        V_vec[i] = dxl_vec[CGtoCX(nc_x, i)]*dyl_vec[CGtoCY(nc_xy, nc_x, i)]*dzl_vec[CGtoCZ(nc_xy, i)]
    
    tJHF_mat = np.zeros((len(celdasHF_vec), 16)) - 1
    for i in range(len(celdasHF_vec)):
        
        tJHF_mat[i, 0] = vZme1(nc_xy, vZme1(nc_xy, celdasHF_vec[i]))
        tJHF_mat[i, 1] = vZme1(nc_xy, celdasHF_vec[i])
        
        menos = vYme1(nc_xy, nc_x, celdasHF_vec[i])
        if menos == celdasHF_vec[i]:
            
            aux = -1 # vYma1(nc_xy, nc_x, nc_y, celdasHF_vec[i])
            menos = -1
        else:
            
            aux = vYme1(nc_xy, nc_x, menos)
            if aux == menos:
                
                aux = -1
        tJHF_mat[i, 2] = aux
        tJHF_mat[i, 3] = menos
        
        menos = vXme1(nc_x, celdasHF_vec[i])
        if menos == celdasHF_vec[i]:
            
            aux = -1 # vXma1(nc_x, celdasHF_vec[i])
            menos = -1
        else:
            
            aux = vXme1(nc_x, menos)
            if aux == menos:
                
                aux = -1
        
        tJHF_mat[i, 4] = aux
        tJHF_mat[i, 5] = menos
        
        tJHF_mat[i, 6] = celdasHF_vec[i]
        tJHF_mat[i, 7] = vXma1(nc_x, celdasHF_vec[i])
        tJHF_mat[i, 8] = vXma1(nc_x, vXma1(nc_x, celdasHF_vec[i]))
        tJHF_mat[i, 9] = vYma1(nc_xy, nc_x, nc_y, celdasHF_vec[i])
        tJHF_mat[i, 10] = vYma1(nc_xy, nc_x, nc_y, vYma1(nc_xy, nc_x, nc_y, celdasHF_vec[i]))    
        tJHF_mat[i, 11] = vZma1(nc_xy, nc_z, celdasHF_vec[i])
        tJHF_mat[i, 12] = vZma1(nc_xy, nc_z, vZma1(nc_xy, nc_z, celdasHF_vec[i]))
        tJHF_mat[i, 13] = -1
        tJHF_mat[i, 14] = -1
        tJHF_mat[i, 15] = -1
        aux = 13
        for j in range(6):
            if vecinosHF_mat[i, j + 1] > -1:
                
                tJHF_mat[i, aux] = vecinosHF_mat[i, j + 1]
                aux += 1
    
    # np.savetxt('rosa.csv', tJHF_mat, delimiter=',', fmt='%i')
    
    tJveHF_mat = np.zeros((len(celdasVecinasHF_vec), 8)) - 1
    for i in range (len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        tJveHF_mat[i, 7] = ind
        
        if vXme1(nc_x, ind) == ind:
            
            aux = -1
        else:
            
            aux = vXme1(nc_x, ind)
        
        if aux != -1:
            if aux == validacFH(celdasHF_vec, aux):
                
                tJveHF_mat[i, 0] = -2
                tJveHF_mat[i, 6] = aux
            else:
                
                tJveHF_mat[i, 0] = aux
        else:
            
            tJveHF_mat[i, 0] = -1
        
        if vXma1(nc_x, ind) != -1:
            if vXma1(nc_x, ind) == validacFH(celdasHF_vec, vXma1(nc_x, ind)):
                
                tJveHF_mat[i, 1] = -2
                tJveHF_mat[i, 6] = vXma1(nc_x, ind)
            else:
                
                tJveHF_mat[i, 1] = vXma1(nc_x, ind)
        else:
            
            tJveHF_mat[i, 1] = -1
        
        if vYme1(nc_xy, nc_x, ind) == ind:
            
            aux = -1
        else:
            
            aux = vYme1(nc_xy, nc_x, ind)
        
        if aux != -1:
            if aux == validacFH(celdasHF_vec, aux):
                
                tJveHF_mat[i, 2] = -2
                tJveHF_mat[i, 6] = aux
            else:
                
                tJveHF_mat[i, 2] = aux
        else:
            
            tJveHF_mat[i, 2] = -1
        
        if vYma1(nc_xy, nc_x, nc_y, ind) != -1:
            if vYma1(nc_xy, nc_x, nc_y, ind) == validacFH(celdasHF_vec, vYma1(nc_xy, nc_x, nc_y, ind)):
                
                tJveHF_mat[i, 3] = -2
                tJveHF_mat[i, 6] = vYma1(nc_xy, nc_x, nc_y, ind)
            else:
                
                tJveHF_mat[i, 3] = vYma1(nc_xy, nc_x, nc_y, ind)
        else:
            
            tJveHF_mat[i, 3] = -1
        
        if vZme1(nc_xy, ind) != -1:
            if vZme1(nc_xy, ind) == validacFH(celdasHF_vec, vZme1(nc_xy, ind)):
                
                tJveHF_mat[i, 4] = -2
                tJveHF_mat[i, 6] = vZme1(nc_xy, ind)
            else:
                
                tJveHF_mat[i, 4] = vZme1(nc_xy, ind)
        else:
            
            tJveHF_mat[i, 4] = -1
        
        if vZma1(nc_xy, nc_z, ind) != -1:
            if vZma1(nc_xy, nc_z, ind) == validacFH(celdasHF_vec, vZma1(nc_xy, nc_z, ind)):
                
                tJveHF_mat[i, 5] = -2
                tJveHF_mat[i, 6] = vZma1(nc_xy, nc_z, ind)
            else:
                
                tJveHF_mat[i, 5] = vZma1(nc_xy, nc_z, ind)
        else:
            
            tJveHF_mat[i, 5] = -1
    
    # np.savetxt('rosa.csv', tJveHF_mat, delimiter=',', fmt='%i')
    
    tJmatriz_mat = np.zeros((len(celdasMatriz_vec), 6)) - 1
    for i in range (len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        
        if vXme1(nc_x, ind) == ind:
            
            tJmatriz_mat[i, 0] = -1
        else:
            tJmatriz_mat[i, 0] = vXme1(nc_x, ind)
        
        tJmatriz_mat[i, 1] = vXma1(nc_x, ind)
        
        if vYme1(nc_xy, nc_x, ind) == ind:
            
            tJmatriz_mat[i, 2] = -1
        else:
            
            tJmatriz_mat[i, 2] = vYme1(nc_xy, nc_x, ind)
        
        tJmatriz_mat[i, 3] = vYma1(nc_xy, nc_x, nc_y, ind)
        tJmatriz_mat[i, 4] = vZme1(nc_xy, ind)
        tJmatriz_mat[i, 5] = vZma1(nc_xy, nc_z, ind)
    
    # np.savetxt('rosa.csv', tJmatriz_mat, delimiter=',', fmt='%i')
    
    return celdasHF_vec, r_mat, ii_vec, jj_vec, kk_vec, vecinosHF_mat, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, tJHF_mat, tJveHF_mat, tJmatriz_mat

# @jit
def grupoGraficas1(yl_vec, nc_x, xl_vec, nc_y, zl_vec, nc_z): # G1 Graficas de celdas en planos XY, XZ, YZ # 
    
    plt.figure() # Figura No. 1
    y_plot = yl_vec[0] + np.zeros(nc_x + 1)
    plt.plot(xl_vec, y_plot, color = 'r', linewidth = 0.1)
    
    for i in range(1, len(yl_vec)):
        
        y_plot = yl_vec[i] + np.zeros(nc_x + 1)
        plt.plot(xl_vec, y_plot, color = 'r', linewidth = 0.1)
    
    for i in range(len(xl_vec)):
        
        x_plot = xl_vec[i] + np.zeros(nc_y + 1)
        plt.plot(x_plot, yl_vec, color = 'r', linewidth = 0.1)
    
    plt.xlabel('Eje X')
    plt.ylabel('Eje Y')
    plt.savefig('1_GridXY.png', dpi = 1000)
    
    plt.figure() # Figura No. 2
    z_plot = zl_vec[0] + np.zeros(nc_x + 1)
    plt.plot(xl_vec, z_plot, color = 'r', linewidth = 0.1)
    
    for i in range(1, len(zl_vec)):
        
        z_plot = zl_vec[i] + np.zeros(nc_x + 1)
        plt.plot(xl_vec, z_plot, color = 'r', linewidth = 0.1)
    
    for i in range(len(xl_vec)):
        
        x_plot = xl_vec[i] + np.zeros(nc_z + 1)
        plt.plot(x_plot, zl_vec, color = 'r', linewidth = 0.1)
    
    plt.xlabel('Eje X')
    plt.ylabel('Eje Z')
    plt.savefig('2_GridXZ.png', dpi = 1000)
    
    plt.figure() # Figura No. 3
    z_plot = zl_vec[0] + np.zeros(nc_y + 1)
    plt.plot(yl_vec, z_plot, color = 'r', linewidth = 0.1)
    
    for i in range(1, len(zl_vec)):
        
        z_plot = zl_vec[i] + np.zeros(nc_y + 1)
        plt.plot(yl_vec, z_plot, color = 'r', linewidth = 0.1)
    
    for i in range(len(yl_vec)):
        
        y_plot = yl_vec[i] + np.zeros(nc_z + 1)
        plt.plot(y_plot, zl_vec, color = 'r', linewidth = 0.1)
    
    plt.xlabel('Eje Y')
    plt.ylabel('Eje Z')
    plt.savefig('3_GridYZ.png', dpi = 1000)
    
    return 'miau'

def eElipse(bb, aa, val): # Ecuación que regresa y en una ecuación de elipse, val es en el eje x
    
    # Se introduce Eje Menor y Eje Mayor, en ese orden
    if (abs(val) > aa):
        
        numerador = 0
    else:
        
        numerador = (bb**2)*((aa**2) - (val**2))
    
    return (numerador/(aa**2))**0.5

def AElipse(bb, aa, valx, valy): # Ecuación que regresa lado largo de elipse
    
    numerador = (bb**2)*(valx**2) + (aa**2)*(valy**2)
    
    return (numerador/(bb**2))**0.5

def BElipse(bb, aa, valx, valy): # Ecuación que regresa lado corto de elipse
    
    numerador = (bb**2)*(valx**2) + (aa**2)*(valy**2)
    
    return (numerador/(aa**2))**0.5

# @jit
def grupoGraficas2(xF, xc_vec, nc_x, hF, zc_vec, nc_z, wF): # G2 Graficas de proyección eliptica % aa = AElipse(hF, xF, coorx, coorz) # 
    
    elix = np.arange(0, (xF + 100*xc_vec[0]), 50*xc_vec[0]) #
    eliy = np.zeros(len(elix))
    aux_vec = np.zeros(nc_x - 1)
    
    # print(xF, hF, 0, eElipse(hF, xF, 0), xF, eElipse(hF, xF, xF), AElipse(hF, xF, 0, hF), BElipse(hF, xF, 0, hF))
    
    for i in range(len(elix)):
        
        eliy[i] = eElipse(hF, xF, elix[i])
    
    # print(xF, xc_vec[nc_x - 2], xc_vec[nc_x - 1])
    
    for i in range(nc_x - 1):
        
        aux_vec[i] = eElipse(hF, xF, xc_vec[i])
    
    plt.figure() # Figura No. 4
    plt.plot(elix, eliy, linewidth = 0.5)
    plt.plot(xc_vec[0:(nc_x - 1)], aux_vec, '*', color = [1, 0, 0.3]) #
    
    for j in range(25):
        
        coorx = xc_vec[ran.randint(0, (nc_x - 1))]
        coorz = abs(zc_vec[ran.randint(0, (nc_z - 1))])
        aa = AElipse(hF, xF, coorx, coorz)
        bb = BElipse(hF, xF, coorx, coorz)
        # print(coorx, '\t', coorz, '\t', aa, '\t', bb)
        
        elixint = np.arange(0, (aa + 100*xc_vec[0]), 50*xc_vec[0]) #
        eliyint = np.zeros(len(elixint))
        for i in range(len(elixint)):
            
            eliyint[i] = eElipse(bb, aa, elixint[i])
        
        plt.plot(elixint, eliyint, linewidth = 0.5)
        plt.plot(coorx, coorz, '*', color = [0.3, 0, 0.3]) #
    
    plt.xlabel('Eje X')
    plt.ylabel('Eje Z')
    plt.savefig('4_ElipsesXZ.png', dpi=200)
    
    # print(xF, 0.5*wF, 0, eElipse(0.5*wF, xF, 0), xF, eElipse(0.5*wF, xF, xF))
    
    elix = np.arange(0, (xF + 100*xc_vec[0]), 50*xc_vec[0]) #
    eliy = np.zeros(len(elix))
    
    for i in range(len(elix)):
        
        eliy[i] = eElipse(0.5*wF, xF, elix[i])
    
    aux_vec = np.zeros(nc_x - 1)
    for i in range(nc_x - 1):
        
        aux_vec[i] = eElipse(0.5*wF, xF, xc_vec[i])
    
    plt.figure() # Figura No. 5
    plt.plot(elix, eliy, linewidth = 0.5)
    plt.plot(xc_vec[0:(nc_x - 1)], aux_vec, '*', color = [1, 0, 0.3]) #
    
    for j in range(25):
        
        coorx = xc_vec[ran.randint(0, (nc_x - 1))]
        coory = 0.5*wF*ran.random()
        aa = AElipse(0.5*wF, xF, coorx, coory)
        bb = BElipse(0.5*wF, xF, coorx, coory)
        # print(coorx, '\t', coory, '\t', aa, '\t', bb)
        
        elixint = np.arange(0, (aa + 100*xc_vec[0]), 50*xc_vec[0]) #
        eliyint = np.zeros(len(elixint))
        for i in range(len(elixint)):
            
            eliyint[i] = eElipse(bb, aa, elixint[i])
        
        plt.plot(elixint, eliyint, linewidth = 0.5)
        plt.plot(coorx, coory, '*', color = [0.3, 0, 0.3]) #
    
    plt.xlabel('Eje X')
    plt.ylabel('Eje Y')
    plt.savefig('5_ElipsesXY.png', dpi=200)
    
    return 'miau'

# @jit
def vectorToArray3D(nc_x, nc_y, nc_z, aux_vec): # Transforma de un vector a un array tridimensional
    
    nc_t = nc_x*nc_y*nc_z
    nc_xy = nc_x*nc_y
    
    aux_mat = np.zeros((nc_x, nc_y, nc_z))
    for i in range(nc_t):
        
        aux_mat[CGtoCX(nc_x, i), CGtoCY(nc_xy, nc_x, i), CGtoCZ(nc_xy, i)] = aux_vec[i]
    
    return aux_mat

# @jit
def grafica_dife_ini_frac(nc_x, nc_y, nc_z, r_mat, firef, xc_vec, Lx, dfx, D, yc_vec, Ly, dfy, zc_vec, Lz, dfz, fiF_mat, xF, nombre, nombre_clave): # Gráfica Comparativa
    
    valmax = fiF_mat[:, 1:nc_y, :].max()
    valmin = fiF_mat[:, 1:nc_y, :].min()
    distaE = valmax - valmin
    distaL = mt.log10(valmax) - mt.log10(valmin)
    
    auxfical_vec = np.zeros(1) # ... x
    auxfirecal_vec = np.zeros(1) # ... x
    auxrr_vec = np.zeros(1) # ... x
    auxdif_vec1 = np.zeros(1)
    auxdif_vec2 = np.zeros(1)
    auxdif_vec3 = np.zeros(1)
    auxfical_vec[0] = 2000
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z): #
                if 1==1: # i > 0 and j > 1 and k > int(nc_z/2): # r_mat[i, j, k] < (1*xF) and 
                    
                    rr = r_mat[i, j, k]
                    auxfi = (firef/3)*((xc_vec[i]/Lx)**(dfx - D) + (yc_vec[j]/Ly)**(dfy - D) + (abs(zc_vec[k])/Lz)**(dfz - D))
                    # if auxfi > valmax:
                    #     auxfi = valmax
                    # if auxfi < valmin:
                    #     auxfi = valmin
                    if auxfi > 0:
                        
                        if (auxfical_vec[0] == 2000):
                            
                            auxfical_vec[0] = fiF_mat[i, j, k]
                            auxfirecal_vec[0] = auxfi
                            auxrr_vec[0] = rr
                            auxdif_vec1[0] = abs(auxfirecal_vec[0] - auxfical_vec[0])
                            auxdif_vec2[0] = abs(mt.log10(auxfirecal_vec[0]) - mt.log10(auxfical_vec[0]))
                            auxdif_vec3[0] = abs(1 - abs(auxfirecal_vec[0]/auxfical_vec[0]))
                        else:
                            
                            auxfical_vec = np.append(auxfical_vec, fiF_mat[i, j, k])
                            auxfirecal_vec = np.append(auxfirecal_vec, auxfi)
                            auxrr_vec = np.append(auxrr_vec, rr)
                            auxdif_vec1 = np.append(auxdif_vec1, abs(auxfirecal_vec[len(auxfirecal_vec) - 1] - auxfical_vec[len(auxfical_vec) - 1]))
                            auxdif_vec2 = np.append(auxdif_vec2, abs(mt.log10(auxfirecal_vec[len(auxfirecal_vec) - 1]) - mt.log10(auxfical_vec[len(auxfical_vec) - 1])))
                            auxdif_vec3 = np.append(auxdif_vec3, abs(1 - abs(auxfirecal_vec[len(auxfirecal_vec) - 1]/auxfical_vec[len(auxfical_vec) - 1])))   
    
    print(nombre, (np.sum(auxdif_vec1)/(distaE*len(auxdif_vec1)) + np.sum(auxdif_vec2)/(distaL*len(auxdif_vec2)) + abs(distaE - (auxfirecal_vec.max() - auxfirecal_vec.min()))/distaE + abs(distaL - (mt.log10(auxfirecal_vec.max()) - mt.log10(auxfirecal_vec.min())))/distaL)/4)
    
    plt.figure() # Figura No. 6
    plt.semilogy(auxrr_vec, auxfical_vec, '.', label="original")
    plt.semilogy(auxrr_vec, auxfirecal_vec, '.', label="suma")
    plt.legend()
    plt.title('Comparación entre ' + nombre + ' calculada con radio y formula suma')
    plt.xlabel('Radio')
    plt.ylabel(nombre + ' Fractura Natural')
    plt.grid
    plt.savefig(nombre_clave + '_6_ComparacionSum_' + nombre + '.png', dpi=200)
        
    return 'miau'

# @jit
def grafica_dife_k(nc_x, nc_y, nc_z, r_mat, zc_vec, A_kz, alp_kz, kFz_mat, nombre, nombre_clave): # Gráfica Comparativa
    
    valmax = kFz_mat[:, 1:nc_y, :].max()
    valmin = kFz_mat[:, 1:nc_y, :].min()
    distaE = valmax - valmin
    distaL = mt.log10(valmax) - mt.log10(valmin)
    
    auxkcal_vec = np.zeros(1) # ... x
    auxkrecal_vec = np.zeros(1) # ... x
    auxrr_vec = np.zeros(1) # ... x
    auxdif_vec1 = np.zeros(1)
    auxdif_vec2 = np.zeros(1)
    auxdif_vec3 = np.zeros(1)
    auxkcal_vec[0] = 2000
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z): #
                if 1==1: # i > 0 and j > 1 and k > int(nc_z/2): # r_mat[i, j, k] < (1*xF) and 
                    
                    rr = r_mat[i, j, k]
                    if nombre == 'kx':
                        
                        auxfi = A_kz*abs(zc_vec[i])**alp_kz
                    elif nombre == 'ky':
                        
                        auxfi = A_kz*abs(zc_vec[j])**alp_kz
                    elif nombre == 'kz':
                        
                        auxfi = A_kz*abs(zc_vec[k])**alp_kz
                    # if auxfi > valmax:
                    #     auxfi = valmax
                    # if auxfi < valmin:
                    #     auxfi = valmin
                    if auxfi > 0:
                        
                        if (auxkcal_vec[0] == 2000):
                            
                            auxkcal_vec[0] = kFz_mat[i, j, k]
                            auxkrecal_vec[0] = auxfi
                            auxrr_vec[0] = rr
                            auxdif_vec1[0] = abs(auxkrecal_vec[0] - auxkcal_vec[0])
                            auxdif_vec2[0] = abs(mt.log10(auxkrecal_vec[0]) - mt.log10(auxkcal_vec[0]))
                            auxdif_vec3[0] = abs(1 - abs(auxkrecal_vec[0]/auxkcal_vec[0]))
                        else:
                            
                            auxkcal_vec = np.append(auxkcal_vec, kFz_mat[i, j, k])
                            auxkrecal_vec = np.append(auxkrecal_vec, auxfi)
                            auxrr_vec = np.append(auxrr_vec, rr)
                            auxdif_vec1 = np.append(auxdif_vec1, abs(auxkrecal_vec[len(auxkrecal_vec) - 1] - auxkcal_vec[len(auxkcal_vec) - 1]))
                            auxdif_vec2 = np.append(auxdif_vec2, abs(mt.log10(auxkrecal_vec[len(auxkrecal_vec) - 1]) - mt.log10(auxkcal_vec[len(auxkcal_vec) - 1])))
                            auxdif_vec3 = np.append(auxdif_vec3, abs(1 - abs(auxkrecal_vec[len(auxkrecal_vec) - 1]/auxkcal_vec[len(auxkcal_vec) - 1])))   
    
    print(nombre, (np.sum(auxdif_vec1)/(distaE*len(auxdif_vec1)) + np.sum(auxdif_vec2)/(distaL*len(auxdif_vec2)) + abs(distaE - (auxkrecal_vec.max() - auxkrecal_vec.min()))/distaE + abs(distaL - (mt.log10(auxkrecal_vec.max()) - mt.log10(auxkrecal_vec.min())))/distaL)/4)
    
    plt.figure() # Figura No. 5
    plt.semilogy(auxrr_vec, auxkcal_vec, '.', label="original")
    plt.semilogy(auxrr_vec, auxkrecal_vec, '.', label="formula")
    plt.legend()
    plt.title('Comparación entre ' + nombre + ' calculada con radio y formula')
    plt.xlabel('Radio')
    plt.ylabel(nombre + ' Fractura Natural')
    plt.grid
    plt.savefig(nombre_clave + '_5_Comparacion_' + nombre + '.png', dpi=200)
    
    return abs(auxkrecal_vec.max() - valmax), abs(valmin - auxkrecal_vec.min())

# @jit
def xgrafica_dife_ini_frac(nc_x, nc_y, nc_z, r_mat, firef, xc_vec, Lx, dfx, D, yc_vec, Ly, dfy, zc_vec, Lz, dfz, fiF_mat, xF, nombre, nombre_clave): # Gráfica Comparativa considerando una porosidad como producto de leyes de potencias de las coordenadas
    
    valmax = fiF_mat[:, 1:nc_y, :].max()
    valmin = fiF_mat[:, 1:nc_y, :].min()
    distaE = valmax - valmin
    distaL = mt.log10(valmax) - mt.log10(valmin)
    
    fioriginal_vec = np.zeros(1) # ... x
    fisuma_vec = np.zeros(1) # ... x
    fiprod_vec = np.zeros(1) # ... x
    rr_vec = np.zeros(1) # ... x
    auxdif_vec1 = np.zeros(1)
    auxdif_vec2 = np.zeros(1)
    auxdif_vec3 = np.zeros(1)
    fioriginal_vec[0] = 2000
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z): #
                if 1==1: # i > 0 and j > 1 and k > int(nc_z/2): # r_mat[i, j, k] < (1*xF) and 
                    
                    rr = r_mat[i, j, k]
                    auxfi = firef*(xc_vec[i]/Lx)**(dfx - D)*(yc_vec[j]/Ly)**(dfy - D)*(abs(zc_vec[k])/Lz)**(dfz - D)
                    # if auxfi > valmax:
                    #     auxfi = valmax
                    # if auxfi < valmin:
                    #     auxfi = valmin
                    if auxfi > 0:
                        
                        if (fioriginal_vec[0] == 2000):
                            
                            fioriginal_vec[0] = fiF_mat[i, j, k]
                            fisuma_vec[0] = (firef/3)*((xc_vec[i]/Lx)**(dfx - D) + (yc_vec[j]/Ly)**(dfy - D) + (abs(zc_vec[k])/Lz)**(dfz - D))
                            fiprod_vec[0] = auxfi
                            rr_vec[0] = rr
                            auxdif_vec1[0] = abs(fiprod_vec[0] - fioriginal_vec[0])
                            auxdif_vec2[0] = abs(mt.log10(fiprod_vec[0]) - mt.log10(fioriginal_vec[0]))
                            auxdif_vec3[0] = abs(1 - abs(fiprod_vec[0]/fioriginal_vec[0]))
                        else:
                            
                            fioriginal_vec = np.append(fioriginal_vec, fiF_mat[i, j, k])
                            fisuma_vec = np.append(fisuma_vec, (firef/3)*((xc_vec[i]/Lx)**(dfx - D) + (yc_vec[j]/Ly)**(dfy - D) + (abs(zc_vec[k])/Lz)**(dfz - D)))
                            fiprod_vec = np.append(fiprod_vec, auxfi)
                            rr_vec = np.append(rr_vec, rr)
                            auxdif_vec1 = np.append(auxdif_vec1, abs(fiprod_vec[len(fiprod_vec) - 1] - fioriginal_vec[len(fioriginal_vec) - 1]))
                            auxdif_vec2 = np.append(auxdif_vec2, abs(mt.log10(fiprod_vec[len(fiprod_vec) - 1]) - mt.log10(fioriginal_vec[len(fioriginal_vec) - 1])))
                            auxdif_vec3 = np.append(auxdif_vec3, abs(1 - abs(fiprod_vec[len(fiprod_vec) - 1]/fioriginal_vec[len(fioriginal_vec) - 1])))
    
    print(nombre, (np.sum(auxdif_vec1)/(distaE*len(auxdif_vec1)) + np.sum(auxdif_vec2)/(distaL*len(auxdif_vec2)) + abs(distaE - (fiprod_vec.max() - fiprod_vec.min()))/distaE + abs(distaL - (mt.log10(fiprod_vec.max()) - mt.log10(fiprod_vec.min())))/distaL)/4)
    
    plt.figure() # Figura No. 6
    # plt.semilogy(rr_vec, fisuma_vec, '.', label="f. suma")
    plt.semilogy(rr_vec, fiprod_vec, '.', label="f. producto")
    plt.semilogy(rr_vec, fioriginal_vec, '.', label="geometríca")
    plt.legend()
    plt.title('Comparación entre ' + nombre + ' calculada con geometría, f. suma y f. producto')
    plt.xlabel('Radio')
    plt.ylabel(nombre + ' Fractura Natural')
    plt.grid
    plt.savefig(nombre_clave + '_6_ComparacionProd_' + nombre + '.png', dpi=200)
        
    return 'miau'

def graficasPVT(pvt_df, nombre_clave): # Gráficas de las curvas pvt
    
    plt.figure() # Figura No. 42
    plt.plot(pvt_df['p'], pvt_df['miu'], linewidth = 0.5)
    plt.title('PVT: presión vs viscosidad')
    plt.xlabel('presión')
    plt.ylabel('viscosidad')
    plt.grid
    plt.savefig(nombre_clave + '_pvsmiu.png', dpi=200)
    
    plt.figure() # Figura No. 43
    plt.plot(pvt_df['p'], pvt_df['Z'], linewidth = 0.5)
    plt.title('PVT: presión vs factor de compresibilidad')
    plt.xlabel('presión')
    plt.ylabel('factor de compresibilidad')
    plt.grid
    plt.savefig(nombre_clave + '_pvsZ.png', dpi=200)
    
    plt.figure() # Figura No. 44
    plt.plot(pvt_df['p'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: presión vs pseudo presión')
    plt.xlabel('presión')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig(nombre_clave + '_pvsm.png', dpi=200)
    
    plt.figure() # Figura No. 45
    plt.plot(pvt_df['miu'], pvt_df['Z'], linewidth = 0.5)
    plt.title('PVT: viscosidad vs factor de compresibilidad')
    plt.xlabel('viscosidad')
    plt.ylabel('factor de compresibilidad')
    plt.grid
    plt.savefig(nombre_clave + '_miuvsZ.png', dpi=200)
    
    plt.figure() # Figura No. 46
    plt.plot(pvt_df['miu'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: viscosidad vs pseudo presión')
    plt.xlabel('viscosidad')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig(nombre_clave + '_miuvsm.png', dpi=200)
    
    plt.figure() # Figura No. 47
    plt.plot(pvt_df['Z'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: factor de compresibilidad vs pseudo presión')
    plt.xlabel('factor de compresibilidad')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig(nombre_clave + '_Zvsm.png', dpi=200)
    
    return 'miau'

def agg(variable_porosidad): # Da el indice de acuerdo a la porosidad
    
    if variable_porosidad == 0 or variable_porosidad == 1:
        
        aux = 0
    elif variable_porosidad == 2:
        
        aux = 1
    elif variable_porosidad == 3:
        
        aux = 2
    
    return aux

# @jit
def deUnoaTres(mpnus_vec): # Pasa un vector ordenado a tres
    
    nc_t = int(len(mpnus_vec)/3)
    mpFnu_vec = np.zeros(nc_t)
    mpinnu_vec = np.zeros(nc_t)
    mporgnu_vec = np.zeros(nc_t)
    
    for i in range(nc_t):
        
        mpFnu_vec[i] = mpnus_vec[3*i + 0]
        mpinnu_vec[i] = mpnus_vec[3*i + 1]
        mporgnu_vec[i] = mpnus_vec[3*i + 2]
    
    return mpFnu_vec, mpinnu_vec, mporgnu_vec

# @jit
def dinamicaPlots(dinamica_df, nombre_clave, nF): # Graficas de dinámica de simulación
    
    tiempo = dinamica_df['Tiempo Total']
    bal_mat = dinamica_df['Balance de Materia']
    norma = dinamica_df['norma(dm)']
    NIT = dinamica_df['NIT']
    Gasto = dinamica_df['Gasto']
    noRee = dinamica_df['noRe']
    pseudopres = dinamica_df['pseudopresion']
    presi = dinamica_df['presion']
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], bal_mat[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Balance de Materia [ft3/día]')
    fig.savefig(nombre_clave + '_bal_mat.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], norma[1:], linewidth = 1)
    # plt.axis([tiempo.min(), tiempo.max(), norma.min(), norma.max()])
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Error [psi2/cp]')
    fig.savefig(nombre_clave + '_dm_norma.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], NIT[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('NIT [adim]')
    fig.savefig(nombre_clave + '_NIT.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], Gasto[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Gasto [ft3/día]')
    fig.savefig(nombre_clave + '_gasto.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], noRee[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('No. Reynolds')
    fig.savefig(nombre_clave + '_noRe.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], pseudopres[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_clave + '_pseudopresion.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], presi[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('presion [psi]')
    fig.savefig(nombre_clave + '_presion.png', dpi=200)
    
    # Grafica de producción acumulativa
    
    tiempoAnios = (1/365)*tiempo
    
    produccion = np.multiply(dinamica_df['Gasto'], dinamica_df['dt'])
    
    produccion_acumulativa = np.zeros(len(tiempo))
    acumulacion = 0
    for i in range (len(tiempo)):
        
        acumulacion += produccion[i]
        produccion_acumulativa[i] = acumulacion
    
    produccion_acumulativa = (0.0000056/5.6145835124493)*nF*produccion_acumulativa
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.plot(tiempoAnios, produccion_acumulativa, linewidth = 1)
    plt.xlabel('tiempo [años]')
    plt.ylabel('Producción Acumulada de Gas [MMscf]')
    fig.savefig(nombre_clave + '_prodAcu.png', dpi=200)
    
    return 'miau'

# @jit
def planoEnCurvas(dt, ind, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, aux_mat, clave_grafica, unidades, nombre_clave): # Curvas de nivel de un plano
    
    fontP = FontProperties()
    fontP.set_size('xx-small')
    
    plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(nc_x):
        
        fi_map = aux_mat[i, 0, :]
        plt.semilogx(zc_vec, fi_map, linewidth = 0.75, label = 'x: ' + str(round(xc_vec[i], 2)) + ' [ft]')
    
    plt.legend(prop=fontP) # , bbox_to_anchor=(1.05, 1), loc='upper left'
    plt.title(clave_grafica + ' plano XZ FH, dt = ' + str(dt), fontsize=10) #  + unidades
    plt.xlabel('Coor log10(Z) [ft]')
    plt.ylabel(clave_grafica + unidades)
    plt.savefig(nombre_clave + '_c_' + clave_grafica + '_' + str(ind) + '_HF.png', dpi=200)
    
    
    plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(1, nc_y):
        
        fi_map = aux_mat[:, i, int(nc_z/2)]
        plt.semilogx(xc_vec, fi_map, linewidth = 0.75, label = 'y: ' + str(round(yc_vec[i], 2)) + ' [ft]')
    
    plt.legend(prop=fontP) # , bbox_to_anchor=(1.05, 1), loc='upper left'
    plt.title(clave_grafica + ' plano XY FN, dt = ' + str(dt), fontsize=10) #  + unidades
    plt.xlabel('Coor log10(X) [ft]')
    plt.ylabel(clave_grafica + unidades)
    plt.savefig(nombre_clave + '_c_' + clave_grafica + '_' + str(ind) + '_xy.png', dpi=200)
    
    
    plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(nc_x):
        
        fi_map = aux_mat[i, 1, :]
        plt.semilogx(zc_vec, fi_map, linewidth = 0.75, label = 'x: ' + str(round(xc_vec[i], 2)) + ' [ft]')
    
    plt.legend(prop=fontP) # , bbox_to_anchor=(1.05, 1), loc='upper left'
    plt.title(clave_grafica + ' plano XZ FN, dt = ' + str(dt), fontsize=10) #  + unidades
    plt.xlabel('Coor log10(Z) [ft]')
    plt.ylabel(clave_grafica + unidades)
    plt.savefig(nombre_clave + '_c_' + clave_grafica + '_' + str(ind) + '_xz.png', dpi=200)
    
    
    plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(1, nc_y):
        
        fi_map = aux_mat[0, i, :]
        plt.semilogx(zc_vec, fi_map, linewidth = 0.75, label = 'y: ' + str(round(yc_vec[i], 2)) + ' [ft]')
    
    plt.legend(prop=fontP) # , bbox_to_anchor=(1.05, 1), loc='upper left'
    plt.title(clave_grafica + ' plano YZ FN, dt = ' + str(dt), fontsize=10) #  + unidades
    plt.xlabel('Coor log10(Z) [ft]')
    plt.ylabel(clave_grafica + unidades)
    plt.savefig(nombre_clave + '_c_' + clave_grafica + '_' + str(ind) + '_yz.png', dpi=200)
    
    return 'miau'

def planos3D(dt, ind, xc_vec, yc_vec, zc_vec, nc_z, clave_grafica, unidades, aux_mat, val_max, val_min, nombre_clave): # Gráficas de planos XY, XZ y YZ
    
    # aux_mat[0, 1, int(nc_z/2)] = val_max
    # aux_mat[0, 1, int(nc_z/2) - 1] = val_min
    # aux_mat[1, 1, int(nc_z/2)] = val_min
    
    # etique = np.linspace(val_min, val_max, 8, endpoint=True)
    
    xc_log = np.log10(xc_vec)
    yc_log = np.log10(yc_vec)
    zc_log = np.log10(zc_vec[int(nc_z/2):len(zc_vec)])
    
    plt.figure()
    xpp, zpp = np.meshgrid(xc_log, zc_log) # 
    cmap = plt.get_cmap('jet')
    fi_map = aux_mat[:, 0, int(nc_z/2):len(zc_vec)].transpose() # 0:nc_x - 1
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    plt.grid(True,which="both",ls="--",c='gray')
    v = np.linspace(fi_map.min(), fi_map.max(), 8, endpoint=True)
    plt.colorbar(ticks=v, format='%0.2f')
    plt.title(clave_grafica + unidades + ' FH, dt = ' + str(dt), fontsize=10)
    plt.xlabel('Coor log10(X) [ft]')
    plt.ylabel('Coor log10(Z) [ft]')
    plt.savefig(nombre_clave + '_' + clave_grafica + '_' + str(ind) + '_HF.png', dpi=200)
    # np.savetxt('rosa.csv', fi_map, delimiter=',', fmt='%f')
    
    plt.figure()
    xpp, ypp = np.meshgrid(xc_log, yc_log[1:len(yc_log)]) # 
    cmap = plt.get_cmap('jet')
    fi_map = aux_mat[:, 1:len(yc_log), int(nc_z/2)].transpose() #  - 2
    plt.contourf(ypp, xpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    plt.grid(True,which="both",ls="--",c='gray')
    v = np.linspace(fi_map.min(), fi_map.max(), 8, endpoint=True)
    plt.colorbar(ticks=v, format='%0.2f')
    plt.title(clave_grafica + unidades + ' plano XY FN, dt = ' + str(dt), fontsize=10)
    plt.xlabel('Coor log10(Y) [ft]')
    plt.ylabel('Coor log10(X) [ft]')
    plt.savefig(nombre_clave + '_' + clave_grafica + '_' + str(ind) + '_xy.png', dpi=200)
    
    plt.figure()
    xpp, zpp = np.meshgrid(xc_log, zc_log) # [0:nc_x - 1]
    cmap = plt.get_cmap('jet')
    fi_map = aux_mat[:, 1, int(nc_z/2):len(zc_vec)].transpose() # 0:nc_x - 1
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    plt.grid(True,which="both",ls="--",c='gray')
    v = np.linspace(fi_map.min(), fi_map.max(), 8, endpoint=True)
    plt.colorbar(ticks=v, format='%0.2f')
    plt.title(clave_grafica + unidades + ' plano XZ FN, dt = ' + str(dt), fontsize=10)
    plt.xlabel('Coor log10(X) [ft]')
    plt.ylabel('Coor log10(Z) [ft]')
    plt.savefig(nombre_clave + '_' + clave_grafica + '_' + str(ind) + '_xz.png', dpi=200)
    
    plt.figure()
    ypp, zpp = np.meshgrid(yc_log[1:len(yc_log)], zc_log) # 
    cmap = plt.get_cmap('jet')
    fi_map = aux_mat[0, 1:len(yc_log), int(nc_z/2):len(zc_vec)].transpose() #  - 2
    plt.contourf(ypp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    plt.grid(True,which="both",ls="--",c='gray')
    v = np.linspace(fi_map.min(), fi_map.max(), 8, endpoint=True)
    plt.colorbar(ticks=v, format='%0.2f')
    plt.title(clave_grafica + unidades + ' plano YZ FN, dt = ' + str(dt), fontsize=10)
    plt.xlabel('Coor log10(Y) [ft]')
    plt.ylabel('Coor log10(Z) [ft]')
    plt.savefig(nombre_clave + '_' + clave_grafica + '_' + str(ind) + '_yz.png', dpi=200)
    
    return 'miau'

def plotLogk_fi(fiF_vec, kFx_vec, kFy_vec, kFz_vec, dt, nombre_clave, ind): # Gráfica fi vs log(k)
    
    plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogy(fiF_vec, kFx_vec, linewidth = 0.75, label = 'kx')
    plt.semilogy(fiF_vec, kFy_vec, linewidth = 0.75, label = 'ky')
    plt.semilogy(fiF_vec, kFz_vec, linewidth = 0.75, label = 'kz')
    plt.legend() # prop=fontP
    plt.title('\u03A6 vs k, dt = ' + str(dt), fontsize=10) #  + unidades
    plt.xlabel('Porosidad')
    plt.ylabel('log10(Permeabilidad)')
    plt.savefig(nombre_clave + '_fi_vs_k_' + str(ind) + '.png', dpi=200)
    
    return 'miau'

# @jit
def gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max): # Gifs de planos dinámicos
    
    xc_log = np.log10(xc_vec)
    yc_log = np.log10(yc_vec)
    zc_log = np.log10(zc_vec[int(nc_z/2):len(zc_vec)])
    
    framesPress = []
    for i in range(ntiempos):
        
        dt = round(tiempo[i], 6)
        aux_vec = dina_mat[i, :]
        aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
        plt.figure()
        xpp, zpp = np.meshgrid(xc_log, zc_log) # 
        plt.title(clave_grafica + unidades + ' FH, dt = ' + str(dt), fontsize=10)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 0, int(nc_z/2):len(zc_vec)].transpose() # 0:nc_x - 1
        plt.contourf(xpp, zpp, fi_map, cmap=cmap, linewidths = 0.75) # , 250
        plt.grid(True,which="both",ls="--",c='gray')
        v = np.linspace(fi_map.min(), val_max, 8, endpoint=True)
        plt.colorbar(ticks=v, format='%0.2f')
        plt.xlabel('Coor log10(X) [ft]')
        plt.ylabel('Coor log10(Z) [ft]')
        stringPressSave = nombre_clave + '_' + clave_grafica + '_HF_' + str(i) + '.png'
        plt.savefig(stringPressSave, dpi=200)
        imgPress = Image.open(stringPressSave)
        framesPress.append(imgPress)
    
    framesPress[0].save(nombre_clave + '_' + clave_grafica + '_HF.gif', format='GIF', append_images=framesPress[1:], save_all=True, duration=1000, loop=0)
    
    framesPress = []
    for i in range(ntiempos):
        
        dt = round(tiempo[i], 6)
        aux_vec = dina_mat[i, :]
        aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
        plt.figure()
        xpp, ypp = np.meshgrid(xc_log, yc_log[1:len(yc_log)]) # 
        plt.title(clave_grafica + unidades + ' plano XY FN, dt = ' + str(dt), fontsize=10)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 1:len(yc_log), int(nc_z/2)].transpose() #  - 2
        plt.contourf(ypp, xpp, fi_map, cmap=cmap, linewidths = 0.75) # , 250
        plt.grid(True,which="both",ls="--",c='gray')
        v = np.linspace(fi_map.min(), val_max, 8, endpoint=True)
        plt.colorbar(ticks=v, format='%0.2f')
        plt.xlabel('Coor log10(Y) [ft]')
        plt.ylabel('Coor log10(X) [ft]')
        stringPressSave = nombre_clave + '_' + clave_grafica + '_xy_' + str(i) + '.png'
        plt.savefig(stringPressSave, dpi=200)
        imgPress = Image.open(stringPressSave)
        framesPress.append(imgPress)
    
    framesPress[0].save(nombre_clave + '_' + clave_grafica + '_xy.gif', format='GIF', append_images=framesPress[1:], save_all=True, duration=1000, loop=0)
    
    framesPress = []
    for i in range(ntiempos):
        
        dt = round(tiempo[i], 6)
        aux_vec = dina_mat[i, :]
        aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
        plt.figure()
        xpp, zpp = np.meshgrid(xc_log, zc_log) # [0:nc_x - 1]
        plt.title(clave_grafica + unidades + ' plano XZ FN, dt = ' + str(dt), fontsize=10)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 1, int(nc_z/2):len(zc_vec)].transpose() # 0:nc_x - 1
        plt.contourf(xpp, zpp, fi_map, cmap=cmap, linewidths = 0.75) # , 250
        plt.grid(True,which="both",ls="--",c='gray')
        v = np.linspace(fi_map.min(), val_max, 8, endpoint=True)
        plt.colorbar(ticks=v, format='%0.2f')
        plt.xlabel('Coor log10(X) [ft]')
        plt.ylabel('Coor log10(Z) [ft]')
        stringPressSave = nombre_clave + '_' + clave_grafica + '_xz_' + str(i) + '.png'
        plt.savefig(stringPressSave, dpi=200)
        imgPress = Image.open(stringPressSave)
        framesPress.append(imgPress)
    
    framesPress[0].save(nombre_clave + '_' + clave_grafica + '_xz.gif', format='GIF', append_images=framesPress[1:], save_all=True, duration=1000, loop=0)
    
    framesPress = []
    for i in range(ntiempos):
        
        dt = round(tiempo[i], 6)
        aux_vec = dina_mat[i, :]
        aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
        plt.figure()
        ypp, zpp = np.meshgrid(yc_log[1:len(yc_log)], zc_log) # 
        plt.title(clave_grafica + unidades + ' plano YZ FN, dt = ' + str(dt), fontsize=10)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[0, 1:len(yc_log), int(nc_z/2):len(zc_vec)].transpose() #  - 2
        plt.contourf(ypp, zpp, fi_map, cmap=cmap, linewidths = 0.75) # , 250
        plt.grid(True,which="both",ls="--",c='gray')
        v = np.linspace(fi_map.min(), val_max, 8, endpoint=True)
        plt.colorbar(ticks=v, format='%0.2f')
        plt.xlabel('Coor log10(Y) [ft]')
        plt.ylabel('Coor log10(Z) [ft]')
        stringPressSave = nombre_clave + '_' + clave_grafica + '_yz_' + str(i) + '.png'
        plt.savefig(stringPressSave, dpi=200)
        imgPress = Image.open(stringPressSave)
        framesPress.append(imgPress)
    
    framesPress[0].save(nombre_clave + '_' + clave_grafica + '_yz.gif', format='GIF', append_images=framesPress[1:], save_all=True, duration=1000, loop=0)
    
    return 'miau'

def pseudoCeldaPlot(nc_x, nc_y, nc_z, mpnus_mat, tiempo, nombre_clave, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec): # Gráficas de Pseudo presion en celda productora y una celda y porosidad aleatoria
    
    # nc_t = nc_x*nc_y*nc_z
    nc_xy = nc_x*nc_y
    
    porosidad = 0
    ind = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    pseudopresion = mpnus_mat[:, 3*ind + agg(porosidad)]
    
    porosidad = int(4*ran.random())
    zona = ran.random()
    ind = celdasHF_vec[int(len(celdasHF_vec)*ran.random())]*(porosidad == 0) + celdasVecinasHF_vec[int(len(celdasVecinasHF_vec)*ran.random())]*(porosidad != 0)*(zona < 0.5) + celdasMatriz_vec[int(len(celdasMatriz_vec)*ran.random())]*(porosidad != 0)*(zona >= 0.5)
    print(porosidad, zona, ind, validacFH(celdasVecinasHF_vec, ind))
    pseudopresion2 = mpnus_mat[:, 3*ind + agg(porosidad)]
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], pseudopresion2[1:], linewidth = 0.75, label = 'c: ' + str(porosidad) + '_' + str(ind))
    plt.semilogx(tiempo[1:], pseudopresion[1:], linewidth = 0.75, label = 'c. p.')
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_clave + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    plt.semilogx(tiempo[1:], pseudopresion2[1:], linewidth = 1)
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_clave + '_pseudouno_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    return 'miau'

def comparativaCelda(nc_x, nc_y, nc_z, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, nombre_list, tiempo_comparacion, nF): # Comparación de dos casos de simulación diferentes
    
    limt = 0.5*0.0000115740740740741
    
    for i in range(len(nombre_list)):
        
        if i == 0:
            
            dina_df_list = [pd.read_excel(nombre_list[i] + '_dinamica.xlsx')]
            mpnu_mat_list = [np.genfromtxt(nombre_list[i] + '_mpnus.csv', delimiter=',')]
            nombre_general = nombre_list[i]
        else:
            
            dina_df_list.append(pd.read_excel(nombre_list[i] + '_dinamica.xlsx'))
            mpnu_mat_list.append(np.genfromtxt(nombre_list[i] + '_mpnus.csv', delimiter=','))
            nombre_general = nombre_general + '_' + nombre_list[i]
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['Balance de Materia'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Balance de Materia [ft3/día]')
    fig.savefig(nombre_general + '_bal_mat.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['norma(dm)'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Error [psi2/cp]')
    fig.savefig(nombre_general + '_dm_norma.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['NIT'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('NIT [adim]')
    fig.savefig(nombre_general + '_NIT.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['Gasto'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('Gasto [ft3/día]')
    fig.savefig(nombre_general + '_gasto.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['noRe'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('No. Reynolds')
    fig.savefig(nombre_general + '_noRe.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion.png', dpi=200)
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['presion'][1:]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('presion [psi]')
    fig.savefig(nombre_general + '_presion.png', dpi=200)
    
    # # Grafica de producción acumulativa
    
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = (1/365)*dina_df_list[i]['Tiempo Total']
        
        produccion = np.multiply(dina_df_list[i]['Gasto'], dina_df_list[i]['dt'])
        produccion_acumulativa = np.zeros(len(dina_df_list[i]['Tiempo Total']))
        acumulacion = 0
        for j in range (len(dina_df_list[i]['Tiempo Total'])):
            
            acumulacion += produccion[j]
            produccion_acumulativa[j] = acumulacion
        y_vector = (0.0000056/5.6145835124493)*nF*produccion_acumulativa
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
        plt.plot(x_vector, y_vector, linewidth = 1, label = nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([- limt, (tiempo_comparacion/365) + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([- limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('tiempo [años]')
    plt.ylabel('Producción Acumulada de Gas [MMscf]')
    fig.savefig(nombre_general + '_prodAcu.png', dpi=200)
    
    # Graficas de comparación con otras celdas
    
    porosidad = 0
    zona = 1
    ind = celdasHF_vec[int(len(celdasHF_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 1
    zona = 2
    ind = celdasVecinasHF_vec[int(len(celdasVecinasHF_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 2
    zona = 2
    ind = celdasVecinasHF_vec[int(len(celdasVecinasHF_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 3
    zona = 2
    ind = celdasVecinasHF_vec[int(len(celdasVecinasHF_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 1
    zona = 3
    ind = celdasMatriz_vec[int(len(celdasMatriz_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 2
    zona = 3
    ind = celdasMatriz_vec[int(len(celdasMatriz_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    porosidad = 3
    zona = 3
    ind = celdasMatriz_vec[int(len(celdasMatriz_vec)*ran.random())]
    print(porosidad, zona, ind)
    fig = plt.figure()
    plt.grid(True,which="both",ls="--",c='gray')
    for i in range(len(nombre_list)):
        
        x_vector = dina_df_list[i]['Tiempo Total'][1:]
        y_vector = dina_df_list[i]['pseudopresion'][1:]
        pse_vec = mpnu_mat_list[i][:, 3*ind + agg(porosidad)]
        if i == 0:
            
            y_min = np.min(y_vector)
            y_max = np.max(y_vector)
            x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        else:
            
            if y_min > np.min(y_vector):
                
                y_min = np.min(y_vector)
            if y_max < np.max(y_vector):
                
                y_max = np.max(y_vector)
            if x_max < np.max(x_vector):
                
                x_max = np.max(x_vector)
            if y_min > np.min(pse_vec):
                
                y_min = np.min(pse_vec)
            if y_max < np.max(pse_vec):
                
                y_max = np.max(pse_vec)
        plt.semilogx(x_vector, y_vector, linewidth = 1, label = 'c.p._' + nombre_list[i])
        plt.semilogx(x_vector, pse_vec[1:], linewidth = 1, label = 'c: ' + str(porosidad) + '_' + str(ind) + '_' + nombre_list[i])
    limabs = 0.02*(y_max - y_min)
    if tiempo_comparacion != 0:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, tiempo_comparacion + limt, y_min - limabs, y_max + limabs])
    else:
        
        plt.axis([dina_df_list[0]['Tiempo Total'][1] - limt, x_max + limt, y_min - limabs, y_max + limabs])
    plt.legend()
    plt.xlabel('log10(tiempo) [día]')
    plt.ylabel('pseudopresion [psi2/cp]')
    fig.savefig(nombre_general + '_pseudopresion_' + str(porosidad) + '_' + str(ind) + '.png', dpi=200)
    
    return 'miau'

# @jit
def arrayEspejo(aux_mat):
    
    if len(aux_mat.shape) == 1:
        
        aux1_mat = np.zeros(aux_mat.shape[0])
        for i in range(aux_mat.shape[0]):
            
            aux1_mat[i] = aux_mat[aux_mat.shape[0] - 1 - i]
    elif len(aux_mat.shape) == 2:
        
        aux1_mat = np.zeros((aux_mat.shape[0], aux_mat.shape[1]))
        for j in range(aux_mat.shape[1]):
            
            for i in range(aux_mat.shape[0]):
                
                aux1_mat[i, j] = aux_mat[aux_mat.shape[0] - 1 - i, j]
    
    return aux1_mat

# @jit
def gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, tipo): # Gifs de planos dinámicos
    
    # tipo = 1 pseudopresion
    # tipo = 2 Permeabilidad
    # tipo = 3 porosidad
    
    xc_log = np.log10(xc_vec)
    yc_log = np.log10(yc_vec)
    zc_log = np.log10(zc_vec[int(nc_z/2):len(zc_vec)])
    
    framesPress = []
    for i in range(ntiempos):
        
        dt = round(tiempo[i], 6)
        aux_vec = dina_mat[i, :]
        aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
        v = np.linspace(aux_vec.min(), aux_vec.max(), 6, endpoint=True)
        
        fig = plt.figure(figsize=(max(xc_log) - min(xc_log) + max(yc_log[1:len(yc_log)]) - min(yc_log[1:len(yc_log)]) + 1.0, 2*(max(zc_log) - min(zc_log))))
        gs = gridspec.GridSpec(2, 2, width_ratios=[(max(xc_log) - min(xc_log))/(max(xc_log) - min(xc_log) + max(yc_log[1:len(yc_log)]) - min(yc_log[1:len(yc_log)])), (max(yc_log[1:len(yc_log)]) - min(yc_log[1:len(yc_log)]))/(max(xc_log) - min(xc_log) + max(yc_log[1:len(yc_log)]) - min(yc_log[1:len(yc_log)]))])
        
        ax1 = fig.add_subplot(gs[0])
        xpp, zpp = np.meshgrid(xc_log, zc_log)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 1, int(nc_z/2):len(zc_vec)].transpose()
        ax1.contourf(xpp, zpp, fi_map, cmap=cmap, linewidths = 0.75)
        ax1.grid(True,which="both",ls="--",c='gray')
        ax1.set_title('FN_XZ', fontsize=10)
        ax1.set(ylabel = 'Coor log10(Z) [ft]')
        ax1.axis([max(xc_log), min(xc_log), min(zc_log), max(zc_log)])
        
        ax2 = fig.add_subplot(gs[1])
        ypp, zpp = np.meshgrid(yc_log[1:len(yc_log)], zc_log)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[0, 1:len(yc_log), int(nc_z/2):len(zc_vec)].transpose()
        im2 = ax2.contourf(ypp, zpp, fi_map, cmap=cmap, linewidths = 0.75)
        ax2.grid(True,which="both",ls="--",c='gray')
        ax2.set_title('FN_YZ', fontsize=10)
        ax2.axis([min(yc_log[1:len(yc_log)]), max(yc_log[1:len(yc_log)]), min(zc_log), max(zc_log)])
        if tipo == 1:
            
            fig.colorbar(im2, ticks=v, format='%i')
        elif tipo == 2:
            
            fig.colorbar(im2, ticks=v, format='%0.4f')
        elif tipo == 3:
            
            fig.colorbar(im2, ticks=v, format='%0.9f')
        
        ax3 = fig.add_subplot(gs[2])
        xpp, zpp = np.meshgrid(xc_log, zc_log)
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 0, int(nc_z/2):len(zc_vec)].transpose()
        ax3.contourf(xpp, zpp, fi_map, cmap=cmap, linewidths = 0.75)
        ax3.grid(True,which="both",ls="--",c='gray')
        ax3.set_title('FH', fontsize=10)
        ax3.set(xlabel = 'Coor log10(X) [ft]', ylabel = 'Coor log10(Z) [ft]')
        ax3.axis([max(xc_log), min(xc_log), min(zc_log), max(zc_log)])
        
        ax4 = fig.add_subplot(gs[3])
        xpp, ypp = np.meshgrid(xc_log, yc_log[1:len(yc_log)])
        cmap = plt.get_cmap('jet')
        fi_map = aux_mat[:, 1:len(yc_log), int(nc_z/2)].transpose()
        im4 = ax4.contourf(ypp, xpp, fi_map, cmap=cmap, linewidths = 0.75)
        ax4.grid(True,which="both",ls="--",c='gray')
        ax4.set_title('FN_XY', fontsize=10)
        ax4.set(xlabel = 'Coor log10(Y) [ft]', ylabel = 'Coor log10(X) [ft]')
        ax4.axis([min(yc_log[1:len(yc_log)]), max(yc_log[1:len(yc_log)]), max(xc_log), min(xc_log)])
        if tipo == 1:
            
            fig.colorbar(im4, ticks=v, format='%i')
        elif tipo == 2:
            
            fig.colorbar(im4, ticks=v, format='%0.4f')
        elif tipo == 3:
            
            fig.colorbar(im4, ticks=v, format='%0.9f')
        
        fig.suptitle(clave_grafica + unidades + ', dt = ' + str(dt), fontsize=12, fontweight='bold')
        stringPressSave = nombre_clave + '_' + clave_grafica + '_' + str(i) + '.png'
        plt.savefig(stringPressSave, dpi=200)
        imgPress = Image.open(stringPressSave)
        framesPress.append(imgPress)
    
    framesPress[0].save(nombre_clave + '_' + clave_grafica + '.gif', format='GIF', append_images=framesPress[1:], save_all=True, duration=1000, loop=0)
    
    return 'miau'




