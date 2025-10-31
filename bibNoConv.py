# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 22:42:56 2020

@author: rosam
"""


# from numba import jit
from scipy import linalg
import math as mt
import numpy as np
import random as ran
import pandas as pd
import matplotlib.pyplot as plt
import time
# import sys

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

# @jit
def mallaNoCeldasDado(wF, ye, rw, hF, theta, zref, xF, nc_x, nc_y, nc_z): # Función para construcción de malla considerando un número de celdas en x, y y z dado # 
    
    Half_wF = 0.5*wF
    wF_log = mt.log10(Half_wF)
    ye_log = mt.log10(ye)
    dy_log = (ye_log - wF_log)/(nc_y - 1)
    
    yl_vec = np.arange(wF_log, (ye_log + dy_log), dy_log)
    yl_vec = np.concatenate([[0], 10**yl_vec]) # Coordenada y lados de celda
    yl_vec[1] = Half_wF
    yl_vec[len(yl_vec) - 1] = ye
    
    yc_vec = np.zeros(nc_y) # Coordenada y centro de celda
    dyl_vec = np.zeros(nc_y) # delta_y entre lados de celdas
    dyc_vec = np.zeros(nc_y - 1) # delta_y entre centros de celdas
    for i in range(nc_y):
        
        yc_vec[i] = (yl_vec[i + 1] + yl_vec[i])/2
        dyl_vec[i] = yl_vec[i + 1] - yl_vec[i]
    
    for i in range(nc_y - 1):
        
        dyc_vec[i] = yc_vec[i + 1] - yc_vec[i]
    
    # Longitud de Celdas en z
    
    rw_log = mt.log10(rw)
    hF_log = mt.log10(hF)
    dz_log = (hF_log - rw_log)/int((nc_z/2) - 1)
    
    zl_vec = np.arange(rw_log, (hF_log + dz_log), dz_log)
    zl_vec = 10**zl_vec
    zl_vec[0] = rw
    zl_vec[len(zl_vec) - 1] = hF
    
    aux = np.zeros(1)
    aux[0] = - zl_vec[len(zl_vec) - 1]
    for i in range(1, len(zl_vec)):
        
        aux = np.append(aux, - zl_vec[len(zl_vec) - i - 1])
    zl_vec = np.concatenate([aux, [0], zl_vec]) # Coordenada z lados de celda
    
    zc_vec = np.zeros(nc_z) # Coordenada z centro de celda
    dzl_vec = np.zeros(nc_z) # delta_z entre lados de celdas
    dzc_vec = np.zeros(nc_z - 1) # delta_z entre centros de celdas
    for i in range(nc_z):
        
        zc_vec[i] = (zl_vec[i + 1] + zl_vec[i])/2
        dzl_vec[i] = zl_vec[i + 1] - zl_vec[i]
    
    D_vec = mt.cos(mt.radians(theta))*zc_vec # Profundidad del centro de la celda
    D_vec = zref - D_vec 
    dD_vec = np.zeros(nc_z - 1) # delta_D entre centros de celdas
    for i in range(nc_z - 1):
        
        dzc_vec[i] = zc_vec[i + 1] - zc_vec[i]
        dD_vec[i] = abs(D_vec[i + 1] - D_vec[i])
    
    # Longitud de Celdas en x
    
    xF_log = mt.log10(xF)
    dx_log = (xF_log - rw_log)/(nc_x - 1)
    
    xl_vec = np.arange(rw_log, (xF_log + 2*dx_log), dx_log)
    xl_vec = np.concatenate([[0], 10**xl_vec]) # Coordenada x lados de celda
    xl_vec[1] = rw
    xl_vec[len(xl_vec) - 2] = xF
    
    xc_vec = np.zeros(nc_x) # Coordenada x centro de celda
    dxl_vec = np.zeros(nc_x) # delta_x entre lados de celdas
    dxc_vec = np.zeros(nc_x - 1) # delta_x entre centros de celdas
    for i in range(nc_x):
        
        xc_vec[i] = (xl_vec[i + 1] + xl_vec[i])/2
        dxl_vec[i] = xl_vec[i + 1] - xl_vec[i]
    
    for i in range(nc_x - 1):
        
        dxc_vec[i] = xc_vec[i + 1] - xc_vec[i]
    
    return xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec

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

def CGtoCX(nc_x, val): # Función de Número de Celda General a Número de Celda en la cordenada X
    
    return val - nc_x*mt.floor(val/nc_x)

def CGtoCY(nc_xy, nc_x, val): # Función de Número de Celda General a Número de Celda en la cordenada Y
    
    return mt.floor((val - nc_xy*mt.floor(val/nc_xy))/nc_x)

def CGtoCZ(nc_xy, val): # Función de Número de Celda General a Número de Celda en la cordenada Z
    
    return mt.floor(val/nc_xy)

def CXYZtoCG(nc_xy, nc_x, valx, valy, valz): # Función de Número de Celda X, Y y Z a Número de Celda General
    
    return valx + valy*nc_x + valz*nc_xy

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

# @jit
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
    plt.savefig('4_ElipsesXZ.png', dpi=1000)
    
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
    plt.savefig('5_ElipsesXY.png', dpi=1000)
    
    return 'miau'

def BElipse3D(bb, aa, cc, valx, valy, valz): # Ecuación que regresa bb de una elipse tridimensional
    
    numerador = (bb**2)*(cc**2)*(valx**2) + (aa**2)*(cc**2)*(valy**2) + (aa**2)*(bb**2)*(valz**2)
    
    return (numerador/((aa**2)*(cc**2)))**0.5

def consLeyPotencias(err, F_esp, x1, x2): # Se obtiene A_const, alp_exp # funLeyPotencias(A_const, alp_exp, valx)
    
    dF = F_esp/1000
    dif = 1
    conta = 0
    while (dif > err): # Identificacion de los A y alpha para la ley de potencias
        
        y1 = F_esp + dF
        y2 = F_esp - dF

        x1_log = mt.log10(x1)
        x2_log = mt.log10(x2)
        y1_log = mt.log10(y1)
        y2_log = mt.log10(y2)

        #Siguiendo la ecuación de la recta: y - y1 = (y2 - y1)/(x2 - x1)*(x - x1)

        m = (y2_log - y1_log)/(x2_log - x1_log)
        b = y1_log - m*x1_log

        alp_exp = m
        A_const = 10**b

        k_med = (A_const/(alp_exp + 1))*x2**alp_exp
        dif = abs(F_esp - k_med)
        #[conta F_esp k_med dif]

        if (dif > err):
            
            dF = dF - dif

        conta = conta + 1

        if (conta > 11):
            
            'Problemas en loop 1'
            dif = 0
    
    return [A_const, alp_exp, dF, conta]

def funSzz(x1, y1, val): # Esfuerzo vertical como función de z

    return 0.813525913*(val - x1) + y1

def consLeyPotenciasFronteras(xx1, yy1, xx2, yy2): # Se obtiene A_const, alp_exp considerando 2 fronteras
    
    if xx2 < xx1:
        
        x1 = xx2
        x2 = xx1
        y1 = yy2
        y2 = yy1
    else:
        
        x1 = xx1
        x2 = xx2
        y1 = yy1
        y2 = yy2
    
    x1_log = mt.log10(x1)
    x2_log = mt.log10(x2)
    y1_log = mt.log10(y1)
    y2_log = mt.log10(y2)
    #Siguiendo la ecuación de la recta: y - y1 = (y2 - y1)/(x2 - x1)*(x - x1)
    m = (y2_log - y1_log)/(x2_log - x1_log)
    b = y1_log - m*x1_log
    alp_exp = m
    A_const = 10**b
    
    return [A_const, alp_exp]

# @jit
def metodoFracturaEsfuerzosKP(rw, p0, nc_x, nc_y, nc_z, r_mat, xF, wF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF): # Calculo de distribución inicial de porosidades, permeabilidades y factor de forma por el método que considera caracteristicas de forma de la FH y de los esfuerzos
    
    nc_xy = nc_x*nc_y
    nc_t = nc_x*nc_y*nc_z
    
    if k_in == 0:
        
        k_in = 0.001
    
    if fi_in == 0:
        
        fi_in = 0.05
    
    # kFN = (kx_NF + ky_NF + kz_NF)/3
    # fiFN = fi_NF
    
    aux_mat = np.zeros((nc_x, nc_y, nc_z))
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(nc_z):
                
                rr = linalg.norm(np.array([xc_vec[i]**2/rw**2, yc_vec[j]**2/(0.5*wF)**2, zc_vec[k]**2/rw**2]))
                aux_mat[i, j, k] = rr
    
    rr_min = linalg.norm(np.array([(1.5*rw)**2/rw**2, (1.5*0.5*wF)**2/(0.5*wF)**2, (1.5*rw)**2/rw**2]))
    rr_max = aux_mat[:, 1:nc_y, :].max()
    
    aux = consLeyPotencias(0.04, kref, 0.5*aux_mat[:, 1:nc_y, :].min(), rr_max)
    alp_auxx = aux[1]
    A_auxx = kref/(aux_mat[:, 1:nc_y, :].min()**alp_auxx)
    aux = consLeyPotenciasFronteras(rr_min, A_auxx*rr_min**alp_auxx, rr_max, k_in)
    A_kNF = aux[0]
    alp_k_NF = aux[1]
    
    aux = consLeyPotencias(0.000004, firef, 0.5*aux_mat[:, 1:nc_y, :].min(), rr_max)
    alp_auxx = aux[1]
    A_auxx = firef/(aux_mat[:, 1:nc_y, :].min()**alp_auxx)
    aux = consLeyPotenciasFronteras(rr_min, A_auxx*rr_min**alp_auxx, rr_max, fi_in)
    A_fi_NF = aux[0]
    alp_fi_NF = aux[1]
    
    aux = consLeyPotenciasFronteras(rr_min, sigmaref, rr_max, sigma_R.min()) # sigma_R.max()
    A_sigNF = aux[0]
    alp_sigNF = aux[1]
    
    sigma_vec = np.zeros(nc_t)
    
    fiF_vec = np.zeros(nc_t)
    fiF_mat = np.zeros((nc_x, nc_y, nc_z))
    
    kF_vec = np.zeros(nc_t)
    kFx_vec = np.zeros(nc_t)
    kFy_vec = np.zeros(nc_t)
    kFz_vec = np.zeros(nc_t)
    kF_mat = np.zeros((nc_x, nc_y, nc_z))
    kFx_mat = np.zeros((nc_x, nc_y, nc_z))
    kFy_mat = np.zeros((nc_x, nc_y, nc_z))
    kFz_mat = np.zeros((nc_x, nc_y, nc_z))
    for i in range(nc_x):
        for k in range(nc_z):
            
            rr = r_mat[i, 0, k]
            if rr < xF:
                
                #Permeabilidad
                aa = AElipse(hF, xF, xc_vec[i], zc_vec[k]) # AElipse(hF, xF, xc_vec[i], zc_vec[k]) es el lado largo y en X de la elipse
                auxk = A_kref*aa**alp_kref
                auxkx = auxk
                auxky = auxk
                auxkz = auxk
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = A_firef*aa**alp_firef
                
                # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
                auxsig = A_sigref*aa**alp_sigref                
            else:
                
                auxkx = A_kNF*rr**alp_k_NF
                if auxkx > 1*kref:
                    
                    auxkx = 1*kref
                auxky = auxkx*(abs(Syy - p0)/Sxx)
                if auxky > 1*kref:
                    
                    auxky = 1*kref
                auxkz = auxkx*(abs(funSzz(zref, Szz, D_vec[k]) - p0)/Sxx)
                if auxkz > 1*kref:
                    
                    auxkz = 1*kref
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = A_fi_NF*rr**alp_fi_NF
                if auxfi > 1*firef:
                    
                    auxfi = 1*firef
                
                # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
                auxsig = A_sigNF*rr**alp_sigNF
                if auxsig > 1*sigmaref:
                    
                    auxsig = 1*sigmaref
                        
            kF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
            kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkx
            kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxky
            kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkz
            kF_mat[i, 0, k] = auxk
            kFx_mat[i, 0, k] = auxkx
            kFy_mat[i, 0, k] = auxky
            kFz_mat[i, 0, k] = auxkz
            
            # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
            fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
            fiF_mat[i, 0, k] = auxfi
            
            # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
            sigma_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxsig
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                rr = r_mat[i, j, k]
                                
                # Distribución de Permeabilidad para Fracturas Naturales
                
                auxkx = A_kNF*rr**alp_k_NF
                if auxkx > 1*kref:
                    
                    auxkx = 1*kref
                auxky = auxkx*(abs(Syy - p0)/Sxx)
                if auxky > 1*kref:
                    
                    auxky = 1*kref
                auxkz = auxkx*(abs(funSzz(zref, Szz, D_vec[k]) - p0)/Sxx)
                if auxkz > 1*kref:
                    
                    auxkz = 1*kref
                kF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxk
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkz
                kF_mat[i, j, k] = auxk
                kFx_mat[i, j, k] = auxkx
                kFy_mat[i, j, k] = auxky
                kFz_mat[i, j, k] = auxkz
                
                auxfi = A_fi_NF*rr**alp_fi_NF
                if auxfi > 1*firef:
                    
                    auxfi = 1*firef
                
                # Distribución de porosidad para Fracturas Naturales
                
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxfi
                fiF_mat[i, j, k] = auxfi
                
                # Distribución de factor de forma de matriz inorganica a fracturas naturales para Fracturas Naturales
                auxsig = A_sigNF*rr**alp_sigNF
                if auxsig > 1*sigmaref:
                    
                    auxsig = 1*sigmaref
                sigma_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxsig
    
    for i in range(nc_x):
        for k in range(nc_z):
            
            rr = r_mat[i, 0, k]
            if rr < xF:
                
                aa = AElipse(hF, xF, xc_vec[i], zc_vec[k])
                auxk = A_k_HF*aa**alp_k_HF
                auxkx = auxk
                auxky = auxk
                auxkz = auxk
                auxfi = A_fi_HF*aa**alp_fi_HF
                kF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkz
                kF_mat[i, 0, k] = auxk
                kFx_mat[i, 0, k] = auxkx
                kFy_mat[i, 0, k] = auxky
                kFz_mat[i, 0, k] = auxkz
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
                fiF_mat[i, 0, k] = auxfi
    
    # aux_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
    # fi_map = aux_mat[:, :, int(nc_z/2)].transpose()
    # fi_map = aux_mat[:, 0, :].transpose()
    # np.savetxt('rosa.csv', fi_map, delimiter=',', fmt='%f')
    # print(sigma_vec.max(), sigma_vec.min(), sigma_R.min()/sigma_vec.min())
    
    return fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec

# @jit
def metodoElipsesKP(p0, nc_x, nc_y, nc_z, r_mat, wF, kref, k_in, firef, fi_in, xF, hF, xc_vec, yc_vec, zc_vec, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF): # Calculo de distribución inicial de porosidades, permeabilidades y factor de forma por el método de elipses de la fractura hidráulica
    
    nc_xy = nc_x*nc_y
    nc_t = nc_x*nc_y*nc_z
    
    if k_in == 0:
        
        k_in = 0.001
    
    if fi_in == 0:
        
        fi_in = 0.05
    
    sigma_vec = np.zeros(nc_t)
    
    fiF_vec = np.zeros(nc_t)
    fiF_mat = np.zeros((nc_x, nc_y, nc_z))
    
    kFx_vec = np.zeros(nc_t)
    kFy_vec = np.zeros(nc_t)
    kFz_vec = np.zeros(nc_t)
    kFx_mat = np.zeros((nc_x, nc_y, nc_z))
    kFy_mat = np.zeros((nc_x, nc_y, nc_z))
    kFz_mat = np.zeros((nc_x, nc_y, nc_z))

    rr_max = r_mat[:, 1:nc_y, :].max()
    
    aux = consLeyPotencias(0.04, kref, 0.5*r_mat[:, 1:nc_y, :].min(), rr_max)
    alp_auxx = aux[1]
    A_auxx = kref/(r_mat[:, 1:nc_y, :].min()**alp_auxx)
    aux = consLeyPotenciasFronteras(1.5*0.5*wF, A_auxx*(1.5*0.5*wF)**alp_auxx, rr_max, k_in)
    A_ky = aux[0]
    alp_ky = aux[1]
    
    aux = consLeyPotencias(0.000004, firef, 0.5*r_mat[:, 1:nc_y, :].min(), rr_max)
    alp_auxx = aux[1]
    A_auxx = firef/(r_mat[:, 1:nc_y, :].min()**alp_auxx)
    aux = consLeyPotenciasFronteras(1.5*0.5*wF, A_auxx*(1.5*0.5*wF)**alp_auxx, rr_max, fi_in)
    A_fi = aux[0]
    alp_fi = aux[1]
    
    aux = consLeyPotenciasFronteras(1.5*0.5*wF, sigmaref, rr_max, sigma_R.min())
    A_sigin = aux[0]
    alp_sigin = aux[1]
        
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] < xF):
                
                #Permeabilidad
                aa = AElipse(hF, xF, xc_vec[i], zc_vec[k]) # AElipse(hF, xF, xc_vec[i], zc_vec[k]) es el lado largo y en X de la elipse
                auxk = A_kref*aa**alp_kref
                # print(r_mat[i, 0, k], xF, aa, A_kref, alp_kref, auxk)
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFx_mat[i, 0, k] = auxk
                kFy_mat[i, 0, k] = auxk
                kFz_mat[i, 0, k] = auxk
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = A_firef*aa**alp_firef
                
                # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
                auxsigref = A_sigref*aa**alp_sigref
            else:
                
                #Permeabilidad
                aa = BElipse3D(0.5*wF, xF, hF, xc_vec[i], yc_vec[0], zc_vec[k])
                if i == (nc_x - 1):
                    
                    aa = BElipse3D(0.5*wF, xF, hF, xc_vec[i], yc_vec[0] + xF, zc_vec[k])
                
                auxkx = A_ky*aa**alp_ky
                if auxkx > 1*kref:
                    
                    auxkx = 1*kref
                auxky = auxkx*(xF/(0.5*wF))
                if auxky > 1*kref:
                    
                    auxky = 1*kref
                auxkz = auxkx*(xF/hF)
                if auxkz > 1*kref:
                    
                    auxkz = 1*kref
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkz
                kFx_mat[i, 0, k] = auxkx
                kFy_mat[i, 0, k] = auxky
                kFz_mat[i, 0, k] = auxkz
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = A_fi*aa**alp_fi
                if auxfi > firef:
                    
                    auxfi = firef
                
                # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
                auxsigref = A_sigin*aa**alp_sigin
                if auxsigref > 1*sigmaref:
                    
                    auxsigref = 1*sigmaref
            
            # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
            fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
            fiF_mat[i, 0, k] = auxfi
            
            # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias respecto al radio "r" para la FH
            sigma_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxsigref
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                # Distribución de Permeabilidad para Fracturas Naturales
                aa = BElipse3D(0.5*wF, xF, hF, xc_vec[i], yc_vec[j], zc_vec[k])
                if i == (nc_x - 1):
                    
                    aa = BElipse3D(0.5*wF, xF, hF, xc_vec[i], yc_vec[j] + xF, zc_vec[k])
                
                auxkx = A_ky*aa**alp_ky
                if auxkx > 1*kref:
                    
                    auxkx = 1*kref
                auxky = auxkx*(xF/(0.5*wF))
                if auxky > 1*kref:
                    
                    auxky = 1*kref
                auxkz = auxkx*(xF/hF)
                if auxkz > 1*kref:
                    
                    auxkz = 1*kref
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkz
                kFx_mat[i, j, k] = auxkx
                kFy_mat[i, j, k] = auxky
                kFz_mat[i, j, k] = auxkz
                
                # Distribucion de porosidades en leyes de potencias 
                auxfi = A_fi*aa**alp_fi

                if auxfi > 1*firef:
                    
                    auxfi = 1*firef
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxfi
                fiF_mat[i, j, k] = auxfi
                
                # Distribucion de factor de forma de matriz inorganica a fracturas naturales en leyes de potencias 
                auxsig = A_sigin*aa**alp_sigin
                if auxsig > 1*sigmaref:
                    
                    auxsig = 1*sigmaref
                sigma_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxsig
    
    for i in range(nc_x):
        for k in range(nc_z):
            if r_mat[i, 0, k] < xF:
                
                #Permeabilidad
                aa = AElipse(hF, xF, xc_vec[i], zc_vec[k]) # AElipse(hF, xF, xc_vec[i], zc_vec[k]) es el lado largo y en X de la elipse
                auxk = A_k_HF*aa**alp_k_HF
                # print(r_mat[i, 0, k], xF, aa, A_k_HF, alp_k_HF, kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)], auxk)
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxk
                kFx_mat[i, 0, k] = auxk
                kFy_mat[i, 0, k] = auxk
                kFz_mat[i, 0, k] = auxk
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = A_fi_HF*aa**alp_fi_HF
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
                fiF_mat[i, 0, k] = auxfi
    
    return fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec

def methodoDos(rw, p0, nc_x, nc_y, nc_z, r_mat, xF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF, wF): # Ambos metodos: metodoElipsesKP y metodoFracturaEsfuerzosKP
    
    fiF_vecA, fiF_matA, kFx_vecA, kFy_vecA, kFz_vecA, kFx_matA, kFy_matA, kFz_matA, sigma_vecA = metodoFracturaEsfuerzosKP(rw, p0, nc_x, nc_y, nc_z, r_mat, xF, wF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF)
    
    fiF_vecB, fiF_matB, kFx_vecB, kFy_vecB, kFz_vecB, kFx_matB, kFy_matB, kFz_matB, sigma_vecB = metodoElipsesKP(p0, nc_x, nc_y, nc_z, r_mat, wF, kref, k_in, firef, fi_in, xF, hF, xc_vec, yc_vec, zc_vec, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF)
    
    fiF_vec = 0.5*(fiF_vecA + fiF_vecB)
    fiF_mat = 0.5*(fiF_matA + fiF_matB)
    kFx_vec = 0.5*(kFx_vecA + kFx_vecB)
    kFy_vec = 0.5*(kFy_vecA + kFy_vecB)
    kFz_vec = 0.5*(kFz_vecA + kFz_vecB)
    kFx_mat = 0.5*(kFx_matA + kFx_matB)
    kFy_mat = 0.5*(kFy_matA + kFy_matB)
    kFz_mat = 0.5*(kFz_matA + kFz_matB)
    sigma_vec = 0.5*(sigma_vecA + sigma_vecB)
        
    return fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec

def buscaIndex(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, D): # Algoritmo de busqueda de 4 indices en la malla
    
    dftx = -2
    dfty = -2
    dftz = -2
    dftx0 = -2
    dfty0 = -2
    dftz0 = -2
    dftx1 = -2
    dfty1 = -2
    dfty2 = -2
    dfty3 = -2
    
    NIT = 0
    while dftz < 0 or dftz > 2 or dftx < 0 or dftx > 2 or dfty < 0 or dfty > 2 or dftz0 < 0 or dftz0 > 2 or dftx0 < 0 or dftx0 > 2 or dfty0 < 0 or dfty0 > 2 or dftx1 < 0 or dftx1 > 2 or dfty1 < 0 or dfty1 > 2 or dfty2 < 0 or dfty2 > 2 or dfty3 < 0 or dfty3 > 2: # or dftz1 < 0 or dftz1 > 2 or dftx2 < 0 or dftx2 > 2 or dftz2 < 0 or dftz2 > 2 or dftz3 < 0 or dftz3 > 2 or dftx3 < 0 or dftx3 > 2 
        
        inde1 = ran.randint(0, (len(ii_vec)-1))
        inde2 = ran.randint(0, (len(ii_vec)-1))
        inde3 = ran.randint(0, (len(ii_vec)-1))
        inde4 = ran.randint(0, (len(ii_vec)-1))
        inde5 = ran.randint(0, (len(ii_vec)-1))
        while inde5 == inde1 or ii_vec[inde5] == ii_vec[inde1] or jj_vec[inde5] == jj_vec[inde1] or kk_vec[inde5] == kk_vec[inde1] or inde5 == inde2 or ii_vec[inde5] == ii_vec[inde2] or jj_vec[inde5] == jj_vec[inde2] or kk_vec[inde5] == kk_vec[inde2] or inde5 == inde3 or ii_vec[inde5] == ii_vec[inde3] or jj_vec[inde5] == jj_vec[inde3] or kk_vec[inde5] == kk_vec[inde3] or inde5 == inde4 or ii_vec[inde5] == ii_vec[inde4] or jj_vec[inde5] == jj_vec[inde4] or kk_vec[inde5] == kk_vec[inde4] or inde4 == inde1 or ii_vec[inde4] == ii_vec[inde1] or jj_vec[inde4] == jj_vec[inde1] or kk_vec[inde4] == kk_vec[inde1] or inde4 == inde2 or ii_vec[inde4] == ii_vec[inde2] or jj_vec[inde4] == jj_vec[inde2] or kk_vec[inde4] == kk_vec[inde2] or inde4 == inde3 or ii_vec[inde4] == ii_vec[inde3] or jj_vec[inde4] == jj_vec[inde3] or kk_vec[inde4] == kk_vec[inde3] or inde3 == inde1 or ii_vec[inde3] == ii_vec[inde1] or jj_vec[inde3] == jj_vec[inde1] or kk_vec[inde3] == kk_vec[inde1] or inde3 == inde2 or ii_vec[inde3] == ii_vec[inde2] or jj_vec[inde3] == jj_vec[inde2] or kk_vec[inde3] == kk_vec[inde2] or inde2 == inde1 or ii_vec[inde2] == ii_vec[inde1] or jj_vec[inde2] == jj_vec[inde1] or kk_vec[inde2] == kk_vec[inde1]:
            
            inde1 = ran.randint(0, (len(ii_vec)-1))
            inde2 = ran.randint(0, (len(ii_vec)-1))
            inde3 = ran.randint(0, (len(ii_vec)-1))
            inde4 = ran.randint(0, (len(ii_vec)-1))
            inde5 = ran.randint(0, (len(ii_vec)-1))
            # inde6 = ran.randint(0, (len(ii_vec)-1))
            NIT = NIT + 1
        
        aux = consLeyPotenciasFronteras(yc_vec[int(jj_vec[inde1])], kFy_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])], yc_vec[int(jj_vec[inde2])], kFy_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])])
        # A_ky = aux[0]
        alp_ky = aux[1]
        # kyref = A_ky*Lref**alp_ky
        dfty = alp_ky + D
        
        aux = consLeyPotenciasFronteras(xc_vec[int(ii_vec[inde3])], kFx_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])], xc_vec[int(ii_vec[inde2])], kFx_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])])
        # A_kx = aux[0]
        alp_kx = aux[1]
        # kxref = A_kx*Lref**alp_kx
        dftx = alp_kx + D
        
        aux = consLeyPotenciasFronteras(abs(zc_vec[int(kk_vec[inde3])]), kFz_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])], abs(zc_vec[int(kk_vec[inde4])]), kFz_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])])
        # A_kz = aux[0]
        alp_kz = aux[1]
        # kzref = A_kz*Lref**alp_kz
        dftz = alp_kz + D
        
        aux = consLeyPotenciasFronteras(yc_vec[int(jj_vec[inde1])], kFy_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])], yc_vec[int(jj_vec[inde3])], kFy_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])])
        # A_ky = aux[0]
        alp_ky = aux[1]
        # kyref = A_ky*Lref**alp_ky
        dfty0 = alp_ky + D
        
        aux = consLeyPotenciasFronteras(xc_vec[int(ii_vec[inde4])], kFx_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])], xc_vec[int(ii_vec[inde2])], kFx_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])])
        # A_kx = aux[0]
        alp_kx = aux[1]
        # kxref = A_kx*Lref**alp_kx
        dftx0 = alp_kx + D
        
        aux = consLeyPotenciasFronteras(abs(zc_vec[int(kk_vec[inde3])]), kFz_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])], abs(zc_vec[int(kk_vec[inde5])]), kFz_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])])
        # A_kz = aux[0]
        alp_kz = aux[1]
        # kzref = A_kz*Lref**alp_kz
        dftz0 = alp_kz + D
        
        aux = consLeyPotenciasFronteras(yc_vec[int(jj_vec[inde1])], kFy_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])], yc_vec[int(jj_vec[inde4])], kFy_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])])
        # A_ky = aux[0]
        alp_ky = aux[1]
        # kyref = A_ky*Lref**alp_ky
        dfty1 = alp_ky + D
        
        aux = consLeyPotenciasFronteras(xc_vec[int(ii_vec[inde5])], kFx_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])], xc_vec[int(ii_vec[inde2])], kFx_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])])
        # A_kx = aux[0]
        alp_kx = aux[1]
        # kxref = A_kx*Lref**alp_kx
        dftx1 = alp_kx + D
        
        aux = consLeyPotenciasFronteras(yc_vec[int(jj_vec[inde1])], kFy_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])], yc_vec[int(jj_vec[inde5])], kFy_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])])
        # A_ky = aux[0]
        alp_ky = aux[1]
        # kyref = A_ky*Lref**alp_ky
        dfty2 = alp_ky + D
        
        aux = consLeyPotenciasFronteras(yc_vec[int(jj_vec[inde4])], kFy_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])], yc_vec[int(jj_vec[inde5])], kFy_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])])
        # A_ky = aux[0]
        alp_ky = aux[1]
        # kyref = A_ky*Lref**alp_ky
        dfty3 = alp_ky + D
    
    return inde1, inde2, inde3, inde4, inde5

# @jit
def simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec): # Método simple con formula de suma para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
    
    sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
    
    i1 = inde1
    i2 = inde2
    coor1 = yc_vec[int(jj_vec[i1])]/Lref
    coor2 = yc_vec[int(jj_vec[i2])]/Lref
    aux = consLeyPotenciasFronteras(coor1, sigintoNF_mat[int(ii_vec[i1]), int(jj_vec[i1]), int(kk_vec[i1])], coor2, sigintoNF_mat[int(ii_vec[i2]), int(jj_vec[i2]), int(kk_vec[i2])])
    sig_y = aux[0]
    gam_y = aux[1]
    dsy = gam_y + D
    
    i1 = inde3
    coor1 = xc_vec[int(ii_vec[i1])]/Lref
    coor2 = xc_vec[int(ii_vec[i2])]/Lref
    aux = consLeyPotenciasFronteras(coor1, sigintoNF_mat[int(ii_vec[i1]), int(jj_vec[i1]), int(kk_vec[i1])], coor2, sigintoNF_mat[int(ii_vec[i2]), int(jj_vec[i2]), int(kk_vec[i2])])
    sig_x = aux[0]
    gam_x = aux[1]
    dsx = gam_x + D
    
    i1 = inde3
    i2 = inde4
    coor1 = abs(zc_vec[int(kk_vec[i1])]/Lref)
    coor2 = abs(zc_vec[int(kk_vec[i2])]/Lref)
    aux = consLeyPotenciasFronteras(coor1, sigintoNF_mat[int(ii_vec[i1]), int(jj_vec[i1]), int(kk_vec[i1])], coor2, sigintoNF_mat[int(ii_vec[i2]), int(jj_vec[i2]), int(kk_vec[i2])])
    sig_z = aux[0]
    gam_z = aux[1]
    dsz = gam_z + D
    
    # sigref = (1/3)*(sig_x + sig_y + sig_z)
    sigref = np.array([sig_x, sig_y, sig_z]).min()
    
    return dsx, dsy, dsz, sigref

# @jit
def simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec): # Método simple con formula de producto para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
    
    sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
    
    jac_mat = np.zeros((4, 4))
    f_vec = np.zeros(4)
    
    # Ecuación 1
    coorx = xc_vec[int(ii_vec[inde1])]
    coory = yc_vec[int(jj_vec[inde1])]
    coorz = abs(zc_vec[int(kk_vec[inde1])])
    sig_res = sigintoNF_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])]
    jac_mat[0, 0] = mt.log10(coorx/Lref)
    jac_mat[0, 1] = mt.log10(coory/Lref)
    jac_mat[0, 2] = mt.log10(coorz/Lref)
    jac_mat[0, 3] = 1
    f_vec[0] = mt.log10(sig_res)
    
    # Ecuación 2
    coorx = xc_vec[int(ii_vec[inde2])]
    coory = yc_vec[int(jj_vec[inde2])]
    coorz = abs(zc_vec[int(kk_vec[inde2])])
    sig_res = sigintoNF_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])]
    jac_mat[1, 0] = mt.log10(coorx/Lref)
    jac_mat[1, 1] = mt.log10(coory/Lref)
    jac_mat[1, 2] = mt.log10(coorz/Lref)
    jac_mat[1, 3] = 1
    f_vec[1] = mt.log10(sig_res)
    
    # Ecuación 3
    coorx = xc_vec[int(ii_vec[inde3])]
    coory = yc_vec[int(jj_vec[inde3])]
    coorz = abs(zc_vec[int(kk_vec[inde3])])
    sig_res = sigintoNF_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])]
    jac_mat[2, 0] = mt.log10(coorx/Lref)
    jac_mat[2, 1] = mt.log10(coory/Lref)
    jac_mat[2, 2] = mt.log10(coorz/Lref)
    jac_mat[2, 3] = 1
    f_vec[2] = mt.log10(sig_res)
    
    # Ecuación 4
    coorx = xc_vec[int(ii_vec[inde4])]
    coory = yc_vec[int(jj_vec[inde4])]
    coorz = abs(zc_vec[int(kk_vec[inde4])])
    sig_res = sigintoNF_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])]
    jac_mat[3, 0] = mt.log10(coorx/Lref)
    jac_mat[3, 1] = mt.log10(coory/Lref)
    jac_mat[3, 2] = mt.log10(coorz/Lref)
    jac_mat[3, 3] = 1
    f_vec[3] = mt.log10(sig_res)
    
    jac_mat_inv = linalg.inv(jac_mat)
    dtheta_vec = jac_mat_inv.dot(f_vec.transpose()).transpose()
    
    gam_x = dtheta_vec[0]
    gam_y = dtheta_vec[1]
    gam_z = dtheta_vec[2]
    AA = dtheta_vec[3]
    dsx = gam_x + D
    dsy = gam_y + D
    dsz = gam_z + D
    sigref = (10**AA)
    
    return dsx, dsy, dsz, sigref

# @jit
def sacafrec(A_kx_vec, lim, no_int):
    
    vec_min = A_kx_vec.min()
    vec_max = A_kx_vec.max()
    dx = (vec_max - vec_min)/no_int
    lados = [vec_min]
    for i in range(no_int):
        
        lados.append(vec_min + (i + 1)*dx)
    lados = np.array(lados)
    
    frec_vec = np.zeros(no_int)
    for i in range(len(A_kx_vec)):
        
        ind = int((A_kx_vec[i] - vec_min)/dx)
        if ind == no_int:
            
            ind = no_int - 1
        frec_vec[ind] += 1
    
    # print('\n')
    # for i in range(10):
        
    #     print(i, lados[i], lados[i + 1], frec_vec[i])
    
    # print('\n')
    if lim == 1:
        
        datreg = vec_max
    else:
        conta = 1
        while (frec_vec[0:conta].sum()/len(A_kx_vec)) < lim:
            
            conta += 1
        datreg = lados[conta]
    
    # print(conta, frec_vec[0:conta].sum()/len(A_kx_vec), lados[conta])
    # print('\n')
    
    return frec_vec, lados, datreg

# @jit
def subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat): # Subrutina para calcular las thetas y las ks de referencia
    
    A_ky_vec = []
    alp_ky_vec = []
    A_kx_vec = []
    alp_kx_vec = []
    A_kz_vec = []
    alp_kz_vec = []
    for i1 in range(nc_x):
        for i2 in range(i1 + 1, nc_x):
            for j1 in range(1, nc_y):
                for j2 in range(j1 + 1, nc_y):
                    for k1 in range(nc_z): #
                        for k2 in range(k1 + 1, nc_z):
                            
                            aux_y1 = yc_vec[j1]
                            aux_y2 = yc_vec[j2]
                            aux_kFy1 = kFy_mat[i1, j1, k1]
                            aux_kFy2 = kFy_mat[i2, j2, k2]
                            if aux_y1 != aux_y2:
                                
                                aux = consLeyPotenciasFronteras(aux_y1, aux_kFy1, aux_y2, aux_kFy2)
                                if aux[1] > -2 and aux[1] < 0:
                                    
                                    A_ky_vec.append(aux[0])
                                    alp_ky_vec.append(aux[1])
                            
                            aux_x3 = xc_vec[i1]
                            aux_x2 = xc_vec[i2]
                            aux_kFx3 = kFx_mat[i1, j1, k1]
                            aux_kFx2 = kFx_mat[i2, j2, k2]
                            if aux_x3 != aux_x2:
                                
                                aux = consLeyPotenciasFronteras(aux_x3, aux_kFx3, aux_x2, aux_kFx2)
                                if aux[1] > -2 and aux[1] < 0:
                                    
                                    A_kx_vec.append(aux[0])
                                    alp_kx_vec.append(aux[1])
                            
                            aux_z3 = abs(zc_vec[k1])
                            aux_z4 = abs(zc_vec[k2])
                            aux_kFz3 = kFz_mat[i1, j1, k1]
                            aux_kFz4 = kFz_mat[i2, j2, k2]
                            if aux_z3 != aux_z4:
                                
                                aux = consLeyPotenciasFronteras(aux_z3, aux_kFz3, aux_z4, aux_kFz4)
                                if aux[1] > -2 and aux[1] < 0:
                                    
                                    A_kz_vec.append(aux[0])
                                    alp_kz_vec.append(aux[1])
    A_ky_vec = np.array(A_ky_vec)
    alp_ky_vec = np.array(alp_ky_vec)
    A_kx_vec = np.array(A_kx_vec)
    alp_kx_vec = np.array(alp_kx_vec)
    A_kz_vec = np.array(A_kz_vec)
    alp_kz_vec = np.array(alp_kz_vec)
    
    lim1 = 0.86
    lim2 = 0.021875
    no_int = 10000
    
    A_kx_frec, A_kx_lados, A_kx_sup = sacafrec(A_kx_vec, lim1, no_int)
    # contax = 0
    # A_kx = 0
    # alp_kx = 0
    # for i in range(len(A_kx_vec)):
        
    #     if A_kx_vec[i] < A_kx_sup:
            
    #         contax += 1
    #         A_kx += A_kx_vec[i]
    #         alp_kx += alp_kx_vec[i]
    # A_kx = A_kx/contax
    # alp_kx = alp_kx/contax
    
    A_ky_frec, A_ky_lados, A_ky_sup = sacafrec(A_ky_vec, lim1, no_int)
    # contay = 0
    # A_ky = 0
    # alp_ky = 0
    # for i in range(len(A_ky_vec)):
        
    #     if A_ky_vec[i] < A_ky_sup:
            
    #         contay += 1
    #         A_ky += A_ky_vec[i]
    #         alp_ky += alp_ky_vec[i]
    # A_ky = A_ky/contay
    # alp_ky = alp_ky/contay
    
    A_kz_frec, A_kz_lados, A_kz_sup = sacafrec(A_kz_vec, lim1, no_int)
    # contaz = 0
    # A_kz = 0
    # alp_kz = 0
    # for i in range(len(A_kz_vec)):
        
    #     if A_kz_vec[i] < A_kz_sup:
            
    #         contaz += 1
    #         A_kz += A_kz_vec[i]
    #         alp_kz += alp_kz_vec[i]
    # A_kz = A_kz/contaz
    # alp_kz = alp_kz/contaz
    
    # 
    
    alp_kx_frec, alp_kx_lados, alp_kx_sup = sacafrec(alp_kx_vec, lim2, no_int)
    contax = 0
    A_kx = 0
    alp_kx = 0
    for i in range(len(alp_kx_vec)):
        
        if alp_kx_vec[i] < alp_kx_sup and A_kx_vec[i] < A_kx_sup: # > -1.5
            
            contax += 1
            A_kx += A_kx_vec[i]
            alp_kx += alp_kx_vec[i]
    A_kx = A_kx/contax
    alp_kx = alp_kx/contax
    
    alp_ky_frec, alp_ky_lados, alp_ky_sup = sacafrec(alp_ky_vec, lim2, no_int)
    contay = 0
    A_ky = 0
    alp_ky = 0
    for i in range(len(alp_ky_vec)):
        
        if alp_ky_vec[i] < alp_ky_sup and A_ky_vec[i] < A_ky_sup: # > -1.5
            
            contay += 1
            A_ky += A_ky_vec[i]
            alp_ky += alp_ky_vec[i]
    A_ky = A_ky/contay
    alp_ky = alp_ky/contay
    
    alp_kz_frec, alp_kz_lados, alp_kz_sup = sacafrec(alp_kz_vec, lim2, no_int)
    contaz = 0
    A_kz = 0
    alp_kz = 0
    for i in range(len(alp_kz_vec)):
        
        if alp_kz_vec[i] < alp_kz_sup and A_kz_vec[i] < A_kz_sup: # > -1.5
            
            contaz += 1
            A_kz += A_kz_vec[i]
            alp_kz += alp_kz_vec[i]
    A_kz = A_kz/contaz
    alp_kz = alp_kz/contaz
    
    # print(len(alp_kx_vec), len(alp_ky_vec), len(alp_kz_vec), alp_kx_sup, alp_ky_sup, alp_kz_sup)
    # print('\n', A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, lim1, lim2, '\n')
    
    return A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz

# @jit
def subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz): # Subrutina para calcular las thetas y las ks de referencia
    
    # kxref = A_kx*Lref**alp_kx
    # kyref = A_ky*Lref**alp_ky
    # kzref = A_kz*Lref**alp_kz
    theta_x = dfx - alp_kx - D
    theta_y = dfy - alp_ky - D
    theta_z = dfz - alp_kz - D
    if theta_x > 1:
        
        # facfrac1 = theta_x - 1
        theta_x = 1
        # dfx = dfx - facfrac1
    elif theta_x < 0:
        
        # facfrac1 = - theta_x
        theta_x = 0
        # dfx = dfx + facfrac1
    # else:
        
    #     facfrac1 = 0
    
    if theta_y > 1:
        
        # facfrac2 = theta_y - 1
        theta_y = 1
        # dfy = dfy - facfrac2
    elif theta_y < 0:
        
        # facfrac2 = - theta_y
        theta_y = 0
        # dfy = dfy + facfrac2
    # else:
        
    #     facfrac2 = 0
    
    if theta_z > 1:
        
        # facfrac3 = theta_z - 1
        theta_z = 1
        # dfz = dfz - facfrac3
    elif theta_z < 0:
        
        # facfrac3 = - theta_z
        theta_z = 0
        # dfz = dfz + facfrac3
    # else:
        
    #     facfrac3 = 0
    
    kxref = A_kx*Lref**(dfx - theta_x - D)
    kyref = A_ky*Lref**(dfy - theta_y - D)
    kzref = A_kz*Lref**(dfz - theta_z - D)
    
    return theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz

def simpleParaFrac(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, Lref, nc_z, nc_x, nc_y, sigma_vec, fiF_vec, tipo, inde1, inde2, inde3, inde4, inde5): # Método simple para calcular theta_x, theta_y, theta_z, dfx, dfy y dfz considerando Lref = 0.5*wF, kref = k_HF y firef = fi_HF
    
    A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz = subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat)
    
    if inde1 < 0:
    
        firef = 1
        dfx = dfy = dfz = dsx = dsy = dsz = -1
        theta_x = theta_y = theta_z = 2
        kxref = kyref = kzref = 1
        while dfx > 2 or dfx < 0 or dfy > 2 or dfy < 0 or dfz > 2 or dfz < 0 or dsx > 2 or dsx < 0 or dsy > 2 or dsy < 0 or dsz > 2 or dsz < 0 or theta_x > 1 or theta_x < 0 or theta_y > 1 or theta_y < 0 or theta_z > 1 or theta_z < 0: #  or firef > 2*fiF_mat[0, 0, int(nc_z/2)] or firef < 0.7*fiF_mat[0, 0, int(nc_z/2)] or kxref < 100 or kyref < 100 or kzref < 100
            
            inde1, inde2, inde3, inde4, inde5 = buscaIndex(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, D)
            
            if tipo == 'Sum':
                
                dfx, dfy, dfz, firef = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec)
                
                dsx, dsy, dsz, sigma_intoNFref = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec)
                
                theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
            elif tipo == 'Prod':
                
                dfx, dfy, dfz, firef = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec)
                
                dsx, dsy, dsz, sigma_intoNFref = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec)
                
                theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
    else:
        if tipo == 'Sum':
            
            dfx, dfy, dfz, firef = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec)
            
            theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
        elif tipo == 'Prod':
            
            dfx, dfy, dfz, firef = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec)
            
            theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
    
    return dfx, dfy, dfz, theta_x, theta_y, theta_z, kxref, kyref, kzref, firef, inde1, inde2, inde3, inde4, inde5

def sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref): # Función para Newton Raphson para encontrar sigref, Lref, dsx, dsy, dsz caso de la suma
    
    return (sigref/3)*((coorx/Lref)**(dsx - D) + (coory/Lref)**(dsy - D) + (coorz/Lref)**(dsz - D)) - sig_res

# @jit
def sigjnr(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, Lref, D, inde1, inde2, inde3, inde4, sigintoNF_mat, inde5, dsx, dsy, dsz, sigref, dh): # Rutina para calcular el jacobiano y la función de residuos para calcular los valores de conectividad en x, y y z considerando la formula de suma
    
    jac_mat = np.zeros((5, 5))
    f_vec = np.zeros(5)
    
    # Ecuación 1
    coorx = xc_vec[int(ii_vec[inde1])]
    coory = yc_vec[int(jj_vec[inde1])]
    coorz = zc_vec[int(kk_vec[inde1])]
    sig_res = sigintoNF_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])]
    ff = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[0] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    
    if (tipoo == 1):
        
        jac_mat[0, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[0, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[0, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[0, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[0, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 2
    coorx = xc_vec[int(ii_vec[inde2])]
    coory = yc_vec[int(jj_vec[inde2])]
    coorz = zc_vec[int(kk_vec[inde2])]
    sig_res = sigintoNF_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])]
    ff = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[1] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[1, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[1, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 3
    coorx = xc_vec[int(ii_vec[inde3])]
    coory = yc_vec[int(jj_vec[inde3])]
    coorz = zc_vec[int(kk_vec[inde3])]
    sig_res = sigintoNF_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])]
    ff = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[2] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[2, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[2, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 4
    coorx = xc_vec[int(ii_vec[inde4])]
    coory = yc_vec[int(jj_vec[inde4])]
    coorz = zc_vec[int(kk_vec[inde4])]
    sig_res = sigintoNF_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])]
    ff = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[3] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[3, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[3, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 5
    coorx = xc_vec[int(ii_vec[inde5])]
    coory = yc_vec[int(jj_vec[inde5])]
    coorz = zc_vec[int(kk_vec[inde5])]
    sig_res = sigintoNF_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])]
    ff = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[4] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[4, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[4, 4] = ((ffmadh - ff)/dh)
    
    return jac_mat, f_vec

# @jit
def newtonSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec, inde5): # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref
    
    dh = 0.001
    sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
    
    dsx, dsy, dsz, sigref = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec)
    
    dife_new = 544554685
    
    if dsx < 2 and dsx > 0 and dsy < 2 and dsy > 0 and dsz < 2 and dsz > 0: #  and sigref > 0.7*sigintoNF_mat[0, 0, int(nc_z/2)]
        
        valmax = sigintoNF_mat[:, 1:nc_y, :].max()
        valmin = sigintoNF_mat[:, 1:nc_y, :].min()
        distaE = valmax - valmin
        distaL = mt.log10(valmax) - mt.log10(valmin)
        
        auxdif_vec1 = 0
        auxdif_vec2 = 0
        contaC = 0
        new_max = valmin
        new_min = valmax
        for i in range(nc_x):
            for j in range(1, nc_y):
                for k in range(nc_z):
                    
                    auxfical = sigintoNF_mat[i, j, k]
                    auxfirecal = (sigref/3)*((xc_vec[i]/Lref)**(dsx - D) + (yc_vec[j]/Lref)**(dsy - D) + (abs(zc_vec[k])/Lref)**(dsz - D))
                    # if auxfirecal > valmax:
                    #     auxfirecal = valmax
                    # if auxfirecal < valmin:
                    #     auxfirecal = valmin
                    if auxfirecal > 0:
                        
                        if new_max < auxfirecal:
                            
                            new_max = auxfirecal
                        if new_min > auxfirecal:
                            
                            new_min = auxfirecal
                        auxdif_vec1 += abs(auxfirecal - auxfical)
                        auxdif_vec2 += abs(mt.log10(auxfirecal) - mt.log10(auxfical))
                        contaC += 1
        
        dife_best5 = 100000
        if contaC > 0:
            
            dife_new = (auxdif_vec1/(distaE*contaC) + auxdif_vec2/(distaL*contaC) + abs(distaE - (new_max - new_min))/distaE + abs(distaL - (mt.log10(new_max) - mt.log10(new_min)))/distaL)/4
        else:
            
            dife_new = 10000
        
        conta = 0
        while dife_new < dife_best5 and conta < 11 and dsx < 2 and dsx > 0 and dsy < 2 and dsy > 0 and dsz < 2 and dsz > 0: #  and sigref > 0.7*sigintoNF_mat[0, 0, int(nc_z/2)]
            
            dife_best5 = dife_new
            dsx_best = dsx
            dsy_best = dsy
            dsz_best = dsz
            sigref_best = sigref
            Lref_best = Lref
            
            jac_mat, f_vec = sigjnr(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, Lref, D, inde1, inde2, inde3, inde4, sigintoNF_mat, inde5, dsx, dsy, dsz, sigref, dh)
            
            if linalg.det(jac_mat) == 0 or mt.isnan(jac_mat[0, 0]):
                
                dife_new = dife_best5 + 1
            else:
                
                jac_mat_inv = linalg.inv(jac_mat)
                
                f_vec_ver = f_vec.transpose()
                
                dtheta_vec_ver = jac_mat_inv.dot(f_vec_ver)
                dtheta_vec = dtheta_vec_ver.transpose()
                
                while (dsx + dtheta_vec[0]) > 2 or (dsx + dtheta_vec[0]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                while (dsy + dtheta_vec[1]) > 2 or (dsy + dtheta_vec[1]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                while (dsz + dtheta_vec[2]) > 2 or (dsz + dtheta_vec[2]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                dsx += dtheta_vec[0]
                dsy += dtheta_vec[1]
                dsz += dtheta_vec[2]
                sigref += dtheta_vec[3]
                Lref += dtheta_vec[4]
                
                auxdif_vec1 = 0
                auxdif_vec2 = 0
                contaC = 0
                new_max = valmin
                new_min = valmax
                for i in range(nc_x):
                    for j in range(1, nc_y):
                        for k in range(nc_z):
                            
                            auxfical = sigintoNF_mat[i, j, k]
                            auxfirecal = (sigref/3)*((xc_vec[i]/Lref)**(dsx - D) + (yc_vec[j]/Lref)**(dsy - D) + (abs(zc_vec[k])/Lref)**(dsz - D))
                            # if auxfirecal > valmax:
                            #     auxfirecal = valmax
                            # if auxfirecal < valmin:
                            #     auxfirecal = valmin
                            if auxfirecal > 0:
                                
                                if new_max < auxfirecal:
                                    
                                    new_max = auxfirecal
                                if new_min > auxfirecal:
                                    
                                    new_min = auxfirecal
                                auxdif_vec1 += abs(auxfirecal - auxfical)
                                auxdif_vec2 += abs(mt.log10(auxfirecal) - mt.log10(auxfical))
                                contaC += 1
                
                if contaC > 0:
                    
                    dife_new = (auxdif_vec1/(distaE*contaC) + auxdif_vec2/(distaL*contaC) + abs(distaE - (new_max - new_min))/distaE + abs(distaL - (mt.log10(new_max) - mt.log10(new_min)))/distaL)/4
                else:
                    
                    dife_new = 10000
                conta += 1
        
        dsx = dsx_best
        dsy = dsy_best
        dsz = dsz_best
        sigref = sigref_best
        Lref = Lref_best
        if conta < 2:
            
            dife_new = 5445546856556527
        else:
            dife_new = dife_best5
            # print(dsx, dsy, dsz, sigref, Lref, dife_new, conta) # , dtheta_vec[4]
    
    return dsx, dsy, dsz, sigref, Lref, dife_new

def newtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref, D, fiF_mat, firef_entrada, nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, inde1, inde2, inde3, inde4, inde5): # Método Newton Raphson para calcular theta_x, theta_y, theta_z considerando la formula de suma
    
    A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz = subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat)
    
    if inde1 < 0:
        
        NITnewt = 0
        dife_best5 = 5445546856556526
        while NITnewt < 5: # 
            
            inde1, inde2, inde3, inde4, inde5 = buscaIndex(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, D)
            
            dfx, dfy, dfz, firef, Lref, dife = newtonSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec, inde5)
            
            theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
            
            if dife < dife_best5 and dfx <= 2 and dfx >= 0 and dfy <= 2 and dfy >= 0 and dfz <= 2 and dfz >= 0 and theta_x <= 1 and theta_x >= 0 and theta_y <= 1 and theta_y >= 0 and theta_z <= 1 and theta_z >= 0: #  and firef < 2*fiF_mat[0, 0, int(nc_z/2)] and firef > 0.7*fiF_mat[0, 0, int(nc_z/2)] and kxref > 100 and kyref > 100 and kzref > 100 #  and dsx <= 2 and dsx >= 0 and dsy <= 2 and dsy >= 0 and dsz <= 2 and dsz >= 0
                
                inde1_best = inde1
                inde2_best = inde2
                inde3_best = inde3
                inde4_best = inde4
                inde5_best = inde5
                dfx_best = dfx
                dfy_best = dfy
                dfz_best = dfz
                firef_best = firef
                Lref_best = Lref
                dife_best5 = dife
                theta_x_best = theta_x
                theta_y_best = theta_y
                theta_z_best = theta_z
                kxref_best = kxref
                kyref_best = kyref
                kzref_best = kzref
                NITnewt += 1
                # print(NITnewt, dife)
        
        inde1 = inde1_best
        inde2 = inde2_best
        inde3 = inde3_best
        inde4 = inde4_best
        inde5 = inde5_best
        dfx = dfx_best
        dfy = dfy_best
        dfz = dfz_best
        firef = firef_best
        Lref = Lref_best
        dife = dife_best5
        theta_x = theta_x_best
        theta_y = theta_y_best
        theta_z = theta_z_best
        kxref = kxref_best
        kyref = kyref_best
        kzref = kzref_best
    else:
        
        dfx, dfy, dfz, firef, Lref, dife = newtonSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, fiF_vec, inde5)
            
        theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
    
    return kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, dife, inde1, inde2, inde3, inde4, inde5

def sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref): # Función para Newton Raphson para encontrar sigref, Lref, dsx, dsy, dsz caso del producto
    
    return sigref*(coorx/Lref)**(dsx - D)*(coory/Lref)**(dsy - D)*(coorz/Lref)**(dsz - D) - sig_res

# @jit
def sigprodjnr(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, Lref, D, inde1, inde2, inde3, inde4, sigintoNF_mat, inde5, dsx, dsy, dsz, sigref, dh): # Rutina para calcular el jacobiano y la función de residuos para calcular los valores de conectividad en x, y y z considerando la formula de producto
    
    jac_mat = np.zeros((5, 5))
    f_vec = np.zeros(5)
    
    # Ecuación 1
    coorx = xc_vec[int(ii_vec[inde1])]
    coory = yc_vec[int(jj_vec[inde1])]
    coorz = zc_vec[int(kk_vec[inde1])]
    sig_res = sigintoNF_mat[int(ii_vec[inde1]), int(jj_vec[inde1]), int(kk_vec[inde1])]
    ff = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[0] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[0, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[0, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[0, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[0, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[0, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[0, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 2
    coorx = xc_vec[int(ii_vec[inde2])]
    coory = yc_vec[int(jj_vec[inde2])]
    coorz = zc_vec[int(kk_vec[inde2])]
    sig_res = sigintoNF_mat[int(ii_vec[inde2]), int(jj_vec[inde2]), int(kk_vec[inde2])]
    ff = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[1] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[1, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[1, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[1, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[1, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 3
    coorx = xc_vec[int(ii_vec[inde3])]
    coory = yc_vec[int(jj_vec[inde3])]
    coorz = zc_vec[int(kk_vec[inde3])]
    sig_res = sigintoNF_mat[int(ii_vec[inde3]), int(jj_vec[inde3]), int(kk_vec[inde3])]
    ff = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[2] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[2, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[2, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[2, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[2, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 4
    coorx = xc_vec[int(ii_vec[inde4])]
    coory = yc_vec[int(jj_vec[inde4])]
    coorz = zc_vec[int(kk_vec[inde4])]
    sig_res = sigintoNF_mat[int(ii_vec[inde4]), int(jj_vec[inde4]), int(kk_vec[inde4])]
    ff = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[3] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[3, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[3, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[3, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[3, 4] = ((ffmadh - ff)/dh)
    
    # Ecuación 5
    coorx = xc_vec[int(ii_vec[inde5])]
    coory = yc_vec[int(jj_vec[inde5])]
    coorz = zc_vec[int(kk_vec[inde5])]
    sig_res = sigintoNF_mat[int(ii_vec[inde5]), int(jj_vec[inde5]), int(kk_vec[inde5])]
    ff = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, Lref)
    f_vec[4] = - ff
    
    var_c = dsx + dh
    if var_c > 1:
        
        var_c = dsx - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, var_c, dsy, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 0] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 0] = ((ff - ffmadh)/dh)
    
    var_c = dsy + dh
    if var_c > 1:
        
        var_c = dsy - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, var_c, dsz, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 1] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 1] = ((ff - ffmadh)/dh)
    
    var_c = dsz + dh
    if var_c > 1:
        
        var_c = dsz - dh
        tipoo = 2
    else:
        
        tipoo = 1
    
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, var_c, sigref, Lref)
    if (tipoo == 1):
        
        jac_mat[4, 2] = ((ffmadh - ff)/dh)
    else:
        
        jac_mat[4, 2] = ((ff - ffmadh)/dh)
    
    var_c = sigref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, var_c, Lref)
    jac_mat[4, 3] = ((ffmadh - ff)/dh)
    
    var_c = Lref + dh
    ffmadh = sigprodfnr(D, coorx, coory, coorz, sig_res, dsx, dsy, dsz, sigref, var_c)
    jac_mat[4, 4] = ((ffmadh - ff)/dh)
    
    return jac_mat, f_vec

# @jit
def newtonSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec, inde5): # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref formula de producto
    
    dh = 0.001
    sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
    
    dsx, dsy, dsz, sigref = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref, D, inde1, inde2, inde3, inde4, sigma_vec)
    
    # print(dsx, dsy, dsz, sigref, Lref)
    
    dife_new = 544554685
    
    if dsx < 2 and dsx > 0 and dsy < 2 and dsy > 0 and dsz < 2 and dsz > 0: #  and sigref > 0.7*sigintoNF_mat[0, 0, int(nc_z/2)]
        
        valmax = sigintoNF_mat[:, 1:nc_y, :].max()
        valmin = sigintoNF_mat[:, 1:nc_y, :].min()
        distaE = valmax - valmin
        distaL = mt.log10(valmax) - mt.log10(valmin)
        
        auxdif_vec1 = 0
        auxdif_vec2 = 0
        contaC = 0
        new_max = valmin
        new_min = valmax
        for i in range(nc_x):
            for j in range(1, nc_y):
                for k in range(nc_z):
                    
                    auxfical = sigintoNF_mat[i, j, k]
                    auxfirecal = sigref*(xc_vec[i]/Lref)**(dsx - D)*(yc_vec[j]/Lref)**(dsy - D)*(abs(zc_vec[k])/Lref)**(dsz - D)
                    # if auxfirecal > valmax:
                    #     auxfirecal = valmax
                    # if auxfirecal < valmin:
                    #     auxfirecal = valmin
                    if auxfirecal > 0:
                        
                        if new_max < auxfirecal:
                            
                            new_max = auxfirecal
                        if new_min > auxfirecal:
                            
                            new_min = auxfirecal
                        auxdif_vec1 += abs(auxfirecal - auxfical)
                        auxdif_vec2 += abs(mt.log10(auxfirecal) - mt.log10(auxfical))
                        contaC += 1
        
        dife_best5 = 1000000
        if contaC > 0:
            
            dife_new = (auxdif_vec1/(distaE*contaC) + auxdif_vec2/(distaL*contaC) + abs(distaE - (new_max - new_min))/distaE + abs(distaL - (mt.log10(new_max) - mt.log10(new_min)))/distaL)/4
        else:
            
            dife_new = 10000
        
        conta = 0
        while dife_new < dife_best5 and conta < 11 and dsx < 2 and dsx > 0 and dsy < 2 and dsy > 0 and dsz < 2 and dsz > 0: #  and sigref > 0.7*sigintoNF_mat[0, 0, int(nc_z/2)]
            
            dife_best5 = dife_new
            dsx_best = dsx
            dsy_best = dsy
            dsz_best = dsz
            sigref_best = sigref
            Lref_best = Lref
            
            jac_mat, f_vec = sigprodjnr(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, Lref, D, inde1, inde2, inde3, inde4, sigintoNF_mat, inde5, dsx, dsy, dsz, sigref, dh)
            
            if linalg.det(jac_mat) == 0 or mt.isnan(jac_mat[0, 0]):
                
                dife_new = dife_best5 + 1
            else:
                
                jac_mat_inv = linalg.inv(jac_mat)
                
                f_vec_ver = f_vec.transpose()
                
                dtheta_vec_ver = jac_mat_inv.dot(f_vec_ver)
                dtheta_vec = dtheta_vec_ver.transpose()
                
                while (dsx + dtheta_vec[0]) > 2 or (dsx + dtheta_vec[0]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                while (dsy + dtheta_vec[1]) > 2 or (dsy + dtheta_vec[1]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                while (dsz + dtheta_vec[2]) > 2 or (dsz + dtheta_vec[2]) < 0:
                    
                    dtheta_vec = (1/10)*dtheta_vec
                
                # conta20 = 0
                # while ((dsx + dtheta_vec[0]) > 2 or (dsx + dtheta_vec[0]) < 0 or (dsy + dtheta_vec[1]) > 2 or (dsy + dtheta_vec[1]) < 0 or (dsz + dtheta_vec[2]) > 2 or (dsz + dtheta_vec[2]) < 0) and conta20 < 11: #  or (sigref + dtheta_vec[3]) < 0 or (Lref + dtheta_vec[4]) < 0
                    
                #     dtheta_vec = (1/10)*dtheta_vec
                #     conta20 += 1
                    
                #     if conta20 > 10:
                        
                #         dtheta_vec = 0*dtheta_vec
                
                dsx += dtheta_vec[0]
                dsy += dtheta_vec[1]
                dsz += dtheta_vec[2]
                sigref += dtheta_vec[3]
                Lref += dtheta_vec[4]
                
                auxdif_vec1 = 0
                auxdif_vec2 = 0
                contaC = 0
                new_max = valmin
                new_min = valmax
                for i in range(nc_x):
                    for j in range(1, nc_y):
                        for k in range(nc_z):
                            
                            auxfical = sigintoNF_mat[i, j, k]
                            auxfirecal = sigref*(xc_vec[i]/Lref)**(dsx - D)*(yc_vec[j]/Lref)**(dsy - D)*(abs(zc_vec[k])/Lref)**(dsz - D)
                            # if auxfirecal > valmax:
                            #     auxfirecal = valmax
                            # if auxfirecal < valmin:
                            #     auxfirecal = valmin
                            if auxfirecal > 0:
                                
                                if new_max < auxfirecal:
                                    
                                    new_max = auxfirecal
                                if new_min > auxfirecal:
                                    
                                    new_min = auxfirecal
                                auxdif_vec1 += abs(auxfirecal - auxfical)
                                auxdif_vec2 += abs(mt.log10(auxfirecal) - mt.log10(auxfical))
                                contaC += 1
                
                if contaC > 0:
                    
                    dife_new = (auxdif_vec1/(distaE*contaC) + auxdif_vec2/(distaL*contaC) + abs(distaE - (new_max - new_min))/distaE + abs(distaL - (mt.log10(new_max) - mt.log10(new_min)))/distaL)/4
                else:
                    
                    dife_new = 10000
                conta += 1
        
        dsx = dsx_best
        dsy = dsy_best
        dsz = dsz_best
        sigref = sigref_best
        Lref = Lref_best
        # if conta < 2:
            
        #     dife_new = 54455468
        # else:
            
        dife_new = dife_best5
            # print(dsx, dsy, dsz, sigref, Lref, dife_new, conta) # , dtheta_vec[4]
    
    return dsx, dsy, dsz, sigref, Lref, dife_new

def xnewtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref_entrada, D, fiF_mat, firef_entrada, nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, inde1, inde2, inde3, inde4, inde5): # Método Newton Raphson para calcular theta_x, theta_y, theta_z considereando Lref considerando una porosidad como producto de leyes de potencias de las coordenadas considerando la formula de producto
    
    A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz = subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat)
    
    if inde1 < 0:
        
        NITnewt = 0
        dife_best5 = 5445546856556526
        while NITnewt < 5: #  and dife_best5 > 0.15
            
            inde1, inde2, inde3, inde4, inde5 = buscaIndex(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, D)
            
            dfx, dfy, dfz, firef, Lref, dife = newtonSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, fiF_vec, inde5)
            
            theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
            
            if dife < dife_best5 and dfx <= 2 and dfx >= 0 and dfy <= 2 and dfy >= 0 and dfz <= 2 and dfz >= 0 and theta_x <= 1 and theta_x >= 0 and theta_y <= 1 and theta_y >= 0 and theta_z <= 1 and theta_z >= 0: # # and kxref > 100 and kyref > 100 and kzref > 100 and firef < 2*fiF_mat[0, 0, int(nc_z/2)] and firef > 0.7*fiF_mat[0, 0, int(nc_z/2)]
                
                inde1_best = inde1
                inde2_best = inde2
                inde3_best = inde3
                inde4_best = inde4
                inde5_best = inde5
                dfx_best = dfx
                dfy_best = dfy
                dfz_best = dfz
                firef_best = firef
                Lref_best = Lref
                dife_best5 = dife
                theta_x_best = theta_x
                theta_y_best = theta_y
                theta_z_best = theta_z
                kxref_best = kxref
                kyref_best = kyref
                kzref_best = kzref
                NITnewt += 1
                # print(NITnewt, dife)
            
        inde1 = inde1_best
        inde2 = inde2_best
        inde3 = inde3_best
        inde4 = inde4_best
        inde5 = inde5_best
        dfx = dfx_best
        dfy = dfy_best
        dfz = dfz_best
        firef = firef_best
        Lref = Lref_best
        dife = dife_best5
        theta_x = theta_x_best
        theta_y = theta_y_best
        theta_z = theta_z_best
        kxref = kxref_best
        kyref = kyref_best
        kzref = kzref_best
    else:
        
        dfx, dfy, dfz, firef, Lref, dife = newtonSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, fiF_vec, inde5)
        
        theta_x, theta_y, theta_z, kxref, kyref, kzref, dfx, dfy, dfz = subRut2(A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz, Lref, D, dfx, dfy, dfz)
    
    return kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, dife, inde1, inde2, inde3, inde4, inde5

def valores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx_sigintoNF, dsy_sigintoNF, dsz_sigintoNF, sigma_intoNFref, Lref_sigintoNF): # + # Valores de leyes de potencias
    
    print('\n', 'Dimensión Euclidiana = D = ', D, '\n')
    print('kxx = kxref * [x/Lx]**alpha_x     donde     alpha_x = dfx - theta_x - D')
    print('Permeabilidad de referencia en x = kx_ref = ', round(kxref, 3))
    print('Lx = ', round(Lx, 5))
    print('Ax = ', round(kxref/(Lx**(dfx - theta_x - D)), 3))
    print('alpha_x = ', round(dfx - theta_x - D, 3))
    print('Dimensión Fractal en x = dfx = ', round(dfx, 3)) # - 1
    print('Conectividad en x = theta_x = ', round(theta_x, 3), '\n')
    
    print('kyy = kyref * [y/Ly]**alpha_y     donde     alpha_y = dfy - theta_y - D')
    print('Permeabilidad de referencia en y = ky_ref = ', round(kyref, 3))
    print('Ly = ', round(Ly, 5))
    print('Ay = ', round(kyref/(Ly**(dfy - theta_y - D)), 3))
    print('alpha_y = ', round(dfy - theta_y - D, 3))
    print('Dimensión Fractal en y = dfy = ', round(dfy, 3)) # - 1
    print('Conectividad en y = theta_y = ', round(theta_y, 3), '\n')
    
    print('kzz = kzref * [z/Lz]**alpha_z     donde     alpha_z = dfz - theta_z - D')
    print('Permeabilidad de referencia en z = kz_ref = ', round(kzref, 3))
    print('Lz = ', round(Lz, 5))
    print('Az = ', round(kzref/(Lz**(dfz - theta_z - D)), 3))
    print('alpha_z = ', round(dfz - theta_z - D, 3))
    print('Dimensión Fractal en z = dfz = ', round(dfz, 3)) # - 1
    print('Conectividad en z = theta_z = ', round(theta_z, 3), '\n')
    
    print('fi_total = (fi_ref/3)*{[x/Lx]**(dfx - D) + [y/Ly]**(dfy - D) + [z/Lz]**(dfz - D)}')
    print('Porosidad de referencia = fi_ref = ', round(firef, 3), '\n')
    
    print('sigma_total = (sigma_ref/3)*{[x/Lx]**(dfx - D) + [y/Ly]**(dfy - D) + [z/Lz]**(dfz - D)}')
    print('Dimensión Euclidiana = D = ', D)
    print('Dimensión Fractal en x = dsx = ', round(dsx_sigintoNF, 3))
    print('Dimensión Fractal en y = dsy = ', round(dsy_sigintoNF, 3))
    print('Dimensión Fractal en z = dsz = ', round(dsz_sigintoNF, 3))
    print('Lref = ', round(Lref_sigintoNF, 5))
    print('Factor de forma de referencia = sigma_ref = ', round(sigma_intoNFref, 3), '\n')
    
    print('inde1: ', inde1, ', inde2: ', inde2, ', inde3: ', inde3, ', inde4: ', inde4, ', inde5: ', inde5, '\n')
    
    return 'miau'

def xvalores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx_sigintoNF, dsy_sigintoNF, dsz_sigintoNF, sigma_intoNFref, Lref_sigintoNF): # Valores de leyes de potencias considerando una porosidad como producto de leyes de potencias de las coordenadas
    
    if True:
        
        print('\n', 'Dimensión Euclidiana = D = ', D, '\n')
        print('kxx = kxref * [x/Lx]**alpha_x     donde     alpha_x = dfx - theta_x - D')
        print('Permeabilidad de referencia en x = kx_ref = ', round(kxref, 3))
        print('Lx = ', round(Lx, 5))
        print('Ax = ', round(kxref/(Lx**(dfx - theta_x - D)), 3))
        print('alpha_x = ', round(dfx - theta_x - D, 3))
        print('Dimensión Fractal en x = dfx = ', round(dfx, 3))
        print('Conectividad en x = theta_x = ', round(theta_x, 3), '\n')
        
        print('kyy = kyref * [y/Ly]**alpha_y     donde     alpha_y = dfy - theta_y - D')
        print('Permeabilidad de referencia en y = ky_ref = ', round(kyref, 3))
        print('Ly = ', round(Ly, 5))
        print('Ay = ', round(kyref/(Ly**(dfy - theta_y - D)), 3))
        print('alpha_y = ', round(dfy - theta_y - D, 3))
        print('Dimensión Fractal en y = dfy = ', round(dfy, 3))
        print('Conectividad en y = theta_y = ', round(theta_y, 3), '\n')
        
        print('kzz = kzref * [z/Lz]**alpha_z     donde     alpha_z = dfz - theta_z - D')
        print('Permeabilidad de referencia en z = kz_ref = ', round(kzref, 3))
        print('Lz = ', round(Lz, 5))
        print('Az = ', round(kzref/(Lz**(dfz - theta_z - D)), 3))
        print('alpha_z = ', round(dfz - theta_z - D, 3))
        print('Dimensión Fractal en z = dfz = ', round(dfz, 3))
        print('Conectividad en z = theta_z = ', round(theta_z, 3), '\n')
        
        print('fi_total = fi_ref*[x/Lx]**(dfx - D)*[y/Ly]**(dfy - D)*[z/Lz]**(dfz - D)')
        print('Average Exponent = ', round((dfx - D + dfy - D + dfz - D)/3, 3))
        print('Porosidad de referencia = fi_ref = ', round(firef, 3), '\n')
        
        print('sigma_total = sigma_ref*[x/Lx]**(dsx - D)*[y/Ly]**(dsy - D)*[z/Lz]**(dsz - D)')
        print('Dimensión Euclidiana = D = ', D)
        print('Dimensión Fractal en x = dsx = ', round(dsx_sigintoNF, 3))
        print('Dimensión Fractal en y = dsy = ', round(dsy_sigintoNF, 3))
        print('Dimensión Fractal en z = dsz = ', round(dsz_sigintoNF, 3))
        print('Average Exponent = ', round((dsx_sigintoNF - D + dsy_sigintoNF - D + dsz_sigintoNF - D)/3, 3))
        print('Lref = ', round(Lref_sigintoNF, 5))
        print('Factor de forma de referencia = sigma_ref = ', round(sigma_intoNFref, 3), '\n')
        print('inde1: ', inde1, ', inde2: ', inde2, ', inde3: ', inde3, ', inde4: ', inde4, ', inde5: ', inde5, '\n')
    elif False:
        
        print('Euclidean dimension = D = ', (D), '\n') # - 1
        # print('kxx = kxref * [x/Lx]**alpha_x     where     alpha_x = dfx - theta_x - D')
        print('Reference permeability X = kx_ref = ', round(kxref, 3))
        print('Lx = ', round(Lx, 5))
        print('alpha_x = ', round(dfx - theta_x - D, 3))
        print('Fractal dimension X = dfx = ', round(dfx, 3)) # - 1
        print('Connectivity X = theta_x = ', round(theta_x, 3), '\n')
    
        # print('kyy = kyref * [y/Ly]**alpha_y     where     alpha_y = dfy - theta_y - D')
        print('Reference permeability Y = ky_ref = ', round(kyref, 3))
        print('Ly = ', round(Ly, 5))
        print('alpha_y = ', round(dfy - theta_y - D, 3))
        print('Fractal dimension Y = dfy = ', round(dfy, 3)) # - 1
        print('Connectivity Y = theta_y = ', round(theta_y, 3), '\n')
    
        # print('kzz = kzref * [z/Lz]**alpha_z     where     alpha_z = dfz - theta_z - D')
        print('Reference permeability Z = kz_ref = ', round(kzref, 3))
        print('Lz = ', round(Lz, 5))
        print('alpha_z = ', round(dfz - theta_z - D, 3))
        print('Fractal dimension Z = dfz = ', round(dfz, 3)) # - 1
        print('Connectivity Z = theta_z = ', round(theta_z, 3), '\n')
    
        # print('fi_total = fi_ref*[x/Lx]**(dfx - D)*[y/Ly]**(dfy - D)*[z/Lz]**(dfz - D)')
        print('Reference porosity = fi_ref = ', round(firef, 3))
    
    return 'miau'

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
    plt.savefig(nombre_clave + '_6_ComparacionSum_' + nombre + '.png', dpi=1000)
        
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
    plt.savefig(nombre_clave + '_5_Comparacion_' + nombre + '.png', dpi=1000)
    
    return abs(auxkrecal_vec.max() - valmax), abs(valmin - auxkrecal_vec.min())

# @jit
def metodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, k_HF, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lx, Ly, Lz, fi_HF, dfx, dfy, dfz, firef, fiF_mat, fiF_vec, nombre, nombre_clave): # Calcula distribución de permeabilidades y porosidades iniciales usando las funciones fractales definidas
    
    # print('miau', Lx, Ly, Lz, fi_HF, dfx, dfy, dfz, firef)
    
    alp_kx = dfx - theta_x - D
    A_kx = kxref/(Lx**alp_kx)
    alp_ky = dfy - theta_y - D
    A_ky = kyref/(Ly**alp_ky)
    alp_kz = dfz - theta_z - D
    A_kz = kzref/(Lz**alp_kz)
    # A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz = subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat)
    
    nc_xy = nc_x*nc_y
    
    grafica_dife_ini_frac(nc_x, nc_y, nc_z, r_mat, firef, xc_vec, Lx, dfx, D, yc_vec, Ly, dfy, zc_vec, Lz, dfz, fiF_mat, xF, nombre, nombre_clave)
    
    ax1 = 0
    ax2 = 0
    if nombre == 'Porosidad':
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, xc_vec, A_kx, alp_kx, kFx_mat, 'kx', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, yc_vec, A_ky, alp_ky, kFy_mat, 'ky', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, zc_vec, A_kz, alp_kz, kFz_mat, 'kz', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        # print(ax1/3, ax2/3)
        
        perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
        for i in range(nc_x):
            for j in range(nc_y):
                for k in range(int(nc_z/2)):
                    
                    perme_mat[i, j, k] = kFy_mat[i, j, (k + int(nc_z/2))]
        
        f=open(nombre_clave + '_per1.txt','ab') # 'per1_' + str(j) + '.txt'
        for j in range(nc_y):
            
            np.savetxt(f, perme_mat[:, j, :], fmt='%f')
            np.savetxt(f, np.array([3]), fmt='%i')
        f.close()
        
        plt.figure() # Figura No. 7
        xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
        cmap = plt.get_cmap('jet')
        k_map = kFy_mat[:, 1:nc_y, int(nc_z/2)].transpose()
        plt.contourf(ypp, xpp, k_map, 250, cmap=cmap, linewidths = 0.75)
        v = np.linspace(k_map.min(), k_map.max(), 10, endpoint=True)
        plt.colorbar(ticks=v, format='%f')
        plt.title('Distribución de Permeabilidad en la Fractura Natural Y')
        plt.xlabel('Coor Y')
        plt.ylabel('Coor X')
        plt.grid
        plt.savefig(nombre_clave + '_7_PermeNFYxy1.png', dpi=1000)
    
    perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(int(nc_z/2)):
                
                perme_mat[i, j, k] = fiF_mat[i, j, (k + int(nc_z/2))]
    
    f=open(nombre_clave + '_' + nombre + '1.txt','ab') # 'per1_' + str(j) + '.txt'
    for j in range(nc_y):
        
        np.savetxt(f, perme_mat[:, j, :], fmt='%f')
        np.savetxt(f, np.array([3]), fmt='%i')
    f.close()
    
    plt.figure() # Figura No. 8
    xpp, zpp = np.meshgrid(xc_vec, zc_vec) # xpp = x pa' plot
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1, :].transpose()
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor X')
    plt.ylabel('Coor Z')
    plt.grid
    plt.savefig(nombre_clave + '_8_' + nombre + 'NFRxz1.png', dpi=1000)
    
    plt.figure() # Figura No. 9
    xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1:nc_y, int(nc_z/2)].transpose()
    plt.contourf(ypp, xpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor Y')
    plt.ylabel('Coor X')
    plt.grid
    plt.savefig(nombre_clave + '_9_' + nombre + 'NFRxy1.png', dpi=1000)
    
    kFx_max = kFx_mat[:, 1:nc_y, :].max()
    kFx_min = kFx_mat[:, 1:nc_y, :].min()
    kFy_max = kFy_mat[:, 1:nc_y, :].max()
    kFy_min = kFy_mat[:, 1:nc_y, :].min()
    kFz_max = kFz_mat[:, 1:nc_y, :].max()
    kFz_min = kFz_mat[:, 1:nc_y, :].min()
    fiF_max = fiF_mat[:, 1:nc_y, :].max()
    fiF_min = fiF_mat[:, 1:nc_y, :].min()
    
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] > xF):
                
                # Distribución de Permeabilidad para Fracturas Naturales
                auxkx = A_kx*xc_vec[i]**alp_kx
                if auxkx > kFx_max:
                    
                    auxkx = kFx_max
                if auxkx < kFx_min:
                    
                    auxkx = kFx_min
                auxky = A_ky*yc_vec[0]**alp_ky
                if auxky > kFy_max:
                    
                    auxky = kFy_max
                if auxky < kFy_min:
                    
                    auxky = kFy_min
                auxkz = A_kz*abs(zc_vec[k])**alp_kz       
                if auxkz > kFz_max:
                    
                    auxkz = kFz_max
                if auxkz < kFz_min:
                    
                    auxkz = kFz_min
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkz
                kFx_mat[i, 0, k] = auxkx
                kFy_mat[i, 0, k] = auxky
                kFz_mat[i, 0, k] = auxkz
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = (firef/3)*((xc_vec[i]/Lx)**(dfx - D) + (yc_vec[0]/Ly)**(dfy - D) + (abs(zc_vec[k])/Lz)**(dfz - D))
                if auxfi > fiF_max:
                    
                    auxfi = fiF_max
                if auxfi < fiF_min:
                    
                    auxfi = fiF_min
                
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
                fiF_mat[i, 0, k] = auxfi
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                # Distribución de Permeabilidad para Fracturas Naturales
                auxkx = A_kx*xc_vec[i]**alp_kx
                if auxkx > kFx_max:
                    
                    auxkx = kFx_max
                if auxkx < kFx_min:
                    
                    auxkx = kFx_min
                auxky = A_ky*yc_vec[j]**alp_ky
                if auxky > kFy_max:
                    
                    auxky = kFy_max
                if auxky < kFy_min:
                    
                    auxky = kFy_min
                auxkz = A_kz*abs(zc_vec[k])**alp_kz       
                if auxkz > kFz_max:
                    
                    auxkz = kFz_max
                if auxkz < kFz_min:
                    
                    auxkz = kFz_min
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkz
                kFx_mat[i, j, k] = auxkx
                kFy_mat[i, j, k] = auxky
                kFz_mat[i, j, k] = auxkz
                
                # Distribución de porosidad para Fracturas Naturales
                auxfi = (firef/3)*((xc_vec[i]/Lx)**(dfx - D) + (yc_vec[j]/Ly)**(dfy - D) + (abs(zc_vec[k])/Lz)**(dfz - D))
                if auxfi > fiF_max:
                    
                    auxfi = fiF_max
                if auxfi < fiF_min:
                    
                    auxfi = fiF_min
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxfi
                fiF_mat[i, j, k] = auxfi
    
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] > xF):
                
                if fiF_mat[i, 0, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = fi_in
                    fiF_mat[i, 0, k] = fi_in
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                if fiF_mat[i, j, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = fi_in
                    fiF_mat[i, j, k] = fi_in
    
    if nombre == 'Porosidad':
        
        perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
        for i in range(nc_x):
            for j in range(nc_y):
                for k in range(int(nc_z/2)):
                    
                    perme_mat[i, j, k] = kFy_mat[i, j, (k + int(nc_z/2))]
        
        f=open(nombre_clave + '_per2.txt','ab') # 'per1_' + str(j) + '.txt'
        for j in range(nc_y):
            
            np.savetxt(f, perme_mat[:, j, :], fmt='%f')
            np.savetxt(f, np.array([3]), fmt='%i')
        f.close()
        
        plt.figure() # Figura No. 7
        xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
        cmap = plt.get_cmap('jet')
        k_map = kFy_mat[:, 1:nc_y, int(nc_z/2)].transpose()
        plt.contourf(ypp, xpp, k_map, 250, cmap=cmap, linewidths = 0.75)
        v = np.linspace(k_map.min(), k_map.max(), 10, endpoint=True)
        plt.colorbar(ticks=v, format='%f')
        plt.title('Distribución de Permeabilidad en la Fractura Natural Y')
        plt.xlabel('Coor Y')
        plt.ylabel('Coor X')
        plt.grid
        plt.savefig(nombre_clave + '_7_PermeNFYxy2.png', dpi=1000)
    
    perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(int(nc_z/2)):
                
                perme_mat[i, j, k] = fiF_mat[i, j, (k + int(nc_z/2))]
    
    f=open(nombre_clave + '_' + nombre + '2.txt','ab') # 'per1_' + str(j) + '.txt'
    for j in range(nc_y):
        
        np.savetxt(f, perme_mat[:, j, :], fmt='%f')
        np.savetxt(f, np.array([3]), fmt='%i')
    f.close()
    
    plt.figure() # Figura No. 8
    xpp, zpp = np.meshgrid(xc_vec, zc_vec) # xpp = x pa' plot
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1, :].transpose()
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor X')
    plt.ylabel('Coor Z')
    plt.grid
    plt.savefig(nombre_clave + '_8_' + nombre + 'NFRxz2.png', dpi=1000)
    
    plt.figure() # Figura No. 9
    xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1:nc_y, int(nc_z/2)].transpose()
    plt.contourf(ypp, xpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor Y')
    plt.ylabel('Coor X')
    plt.grid
    plt.savefig(nombre_clave + '_9_' + nombre + 'NFRxy2.png', dpi=1000)
    
    return kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec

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
    plt.savefig(nombre_clave + '_6_ComparacionProd_' + nombre + '.png', dpi=1000)
        
    return 'miau'

# @jit
def xmetodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, k_HF, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lx, Ly, Lz, fi_HF, dfx, dfy, dfz, firef, fiF_mat, fiF_vec, nombre, nombre_clave): # Calcula distribución de permeabilidades y porosidades iniciales usando las funciones fractales definidas considerando una porosidad como producto de leyes de potencias de las coordenadas
    
    alp_kx = dfx - theta_x - D
    A_kx = kxref/(Lx**alp_kx)
    alp_ky = dfy - theta_y - D
    A_ky = kyref/(Ly**alp_ky)
    alp_kz = dfz - theta_z - D
    A_kz = kzref/(Lz**alp_kz)
    # A_kx, A_ky, A_kz, alp_kx, alp_ky, alp_kz = subRut(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat)
    
    nc_xy = nc_x*nc_y
    
    xgrafica_dife_ini_frac(nc_x, nc_y, nc_z, r_mat, firef, xc_vec, Lx, dfx, D, yc_vec, Ly, dfy, zc_vec, Lz, dfz, fiF_mat, xF, nombre, nombre_clave)
    
    ax1 = 0
    ax2 = 0
    if nombre == 'Porosidad':
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, xc_vec, A_kx, alp_kx, kFx_mat, 'kx', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, yc_vec, A_ky, alp_ky, kFy_mat, 'ky', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        
        aux1, aux2 = grafica_dife_k(nc_x, nc_y, nc_z, r_mat, zc_vec, A_kz, alp_kz, kFz_mat, 'kz', nombre_clave)
        ax1 += aux1
        ax2 += aux2
        
        # print(ax1/3, ax2/3)
        
        perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
        for i in range(nc_x):
            for j in range(nc_y):
                for k in range(int(nc_z/2)):
                    
                    perme_mat[i, j, k] = kFy_mat[i, j, (k + int(nc_z/2))]
        
        f=open(nombre_clave + '_per1.txt','ab') # 'per1_' + str(j) + '.txt'
        for j in range(nc_y):
            
            np.savetxt(f, perme_mat[:, j, :], fmt='%f')
            np.savetxt(f, np.array([3]), fmt='%i')
        f.close()
        
        plt.figure() # Figura No. 7
        xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
        cmap = plt.get_cmap('jet')
        k_map = kFy_mat[:, 1:nc_y, int(nc_z/2)].transpose()
        plt.contourf(ypp, xpp, k_map, 250, cmap=cmap, linewidths = 0.75)
        v = np.linspace(k_map.min(), k_map.max(), 10, endpoint=True)
        plt.colorbar(ticks=v, format='%f')
        plt.title('Distribución de Permeabilidad en la Fractura Natural Y')
        plt.xlabel('Coor Y')
        plt.ylabel('Coor X')
        plt.grid
        plt.savefig(nombre_clave + '_7_PermeNFYxy1.png', dpi=1000)
    
    perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(int(nc_z/2)):
                
                perme_mat[i, j, k] = fiF_mat[i, j, (k + int(nc_z/2))]
    
    f=open(nombre_clave + '_' + nombre + '1.txt','ab') # 'per1_' + str(j) + '.txt'
    for j in range(nc_y):
        
        np.savetxt(f, perme_mat[:, j, :], fmt='%f')
        np.savetxt(f, np.array([3]), fmt='%i')
    f.close()
    
    plt.figure() # Figura No. 8
    xpp, zpp = np.meshgrid(xc_vec, zc_vec) # xpp = x pa' plot
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1, :].transpose()
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor X')
    plt.ylabel('Coor Z')
    plt.grid
    plt.savefig(nombre_clave + '_8_' + nombre + 'NFRxz1.png', dpi=1000)
    
    plt.figure() # Figura No. 9
    xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1:nc_y, int(nc_z/2)].transpose()
    plt.contourf(ypp, xpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor Y')
    plt.ylabel('Coor X')
    plt.grid
    plt.savefig(nombre_clave + '_9_' + nombre + 'NFRxy1.png', dpi=1000)
    
    kFx_max = kFx_mat[:, 1:nc_y, :].max()
    kFx_min = kFx_mat[:, 1:nc_y, :].min()
    kFy_max = kFy_mat[:, 1:nc_y, :].max()
    kFy_min = kFy_mat[:, 1:nc_y, :].min()
    kFz_max = kFz_mat[:, 1:nc_y, :].max()
    kFz_min = kFz_mat[:, 1:nc_y, :].min()
    fiF_max = fiF_mat[:, 1:nc_y, :].max()
    fiF_min = fiF_mat[:, 1:nc_y, :].min()    
    
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] > xF):
                
                # Distribución de Permeabilidad para Fracturas Naturales
                auxkx = A_kx*xc_vec[i]**alp_kx
                if auxkx > kFx_max:
                    
                    auxkx = kFx_max
                if auxkx < kFx_min:
                    
                    auxkx = kFx_min
                auxky = A_ky*yc_vec[0]**alp_ky
                if auxky > kFy_max:
                    
                    auxky = kFy_max
                if auxky < kFy_min:
                    
                    auxky = kFy_min
                auxkz = A_kz*abs(zc_vec[k])**alp_kz       
                if auxkz > kFz_max:
                    
                    auxkz = kFz_max
                if auxkz < kFz_min:
                    
                    auxkz = kFz_min
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxkz
                kFx_mat[i, 0, k] = auxkx
                kFy_mat[i, 0, k] = auxky
                kFz_mat[i, 0, k] = auxkz
                
                # Distribucion de porosidades en leyes de potencias respecto al radio "r" para la FH
                auxfi = firef*(xc_vec[i]/Lx)**(dfx - D)*(yc_vec[0]/Ly)**(dfy - D)*(abs(zc_vec[k])/Lz)**(dfz - D)
                if auxfi > fiF_max:
                    
                    auxfi = fiF_max
                if auxfi < fiF_min:
                    
                    auxfi = fiF_min
                
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = auxfi
                fiF_mat[i, 0, k] = auxfi
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                # Distribución de Permeabilidad para Fracturas Naturales
                auxkx = A_kx*xc_vec[i]**alp_kx
                if auxkx > kFx_max:
                    
                    auxkx = kFx_max
                if auxkx < kFx_min:
                    
                    auxkx = kFx_min
                auxky = A_ky*yc_vec[j]**alp_ky
                if auxky > kFy_max:
                    
                    auxky = kFy_max
                if auxky < kFy_min:
                    
                    auxky = kFy_min
                auxkz = A_kz*abs(zc_vec[k])**alp_kz       
                if auxkz > kFz_max:
                    
                    auxkz = kFz_max
                if auxkz < kFz_min:
                    
                    auxkz = kFz_min
                
                kFx_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkx
                kFy_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxky
                kFz_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxkz
                kFx_mat[i, j, k] = auxkx
                kFy_mat[i, j, k] = auxky
                kFz_mat[i, j, k] = auxkz
                
                # Distribución de porosidad para Fracturas Naturales
                auxfi = firef*(xc_vec[i]/Lx)**(dfx - D)*(yc_vec[j]/Ly)**(dfy - D)*(abs(zc_vec[k])/Lz)**(dfz - D)
                if auxfi > fiF_max:
                    
                    auxfi = fiF_max
                if auxfi < fiF_min:
                    
                    auxfi = fiF_min
                
                fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = auxfi
                fiF_mat[i, j, k] = auxfi
    
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] > xF):
                
                if fiF_mat[i, 0, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = fi_in
                    fiF_mat[i, 0, k] = fi_in
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                if fiF_mat[i, j, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = fi_in
                    fiF_mat[i, j, k] = fi_in
    
    if nombre == 'Porosidad':
        
        perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
        for i in range(nc_x):
            for j in range(nc_y):
                for k in range(int(nc_z/2)):
                    
                    perme_mat[i, j, k] = kFy_mat[i, j, (k + int(nc_z/2))]
        
        f=open(nombre_clave + '_per3.txt','ab') # 'per1_' + str(j) + '.txt'
        for j in range(nc_y):
            
            np.savetxt(f, perme_mat[:, j, :], fmt='%f')
            np.savetxt(f, np.array([3]), fmt='%i')
        f.close()
        
        plt.figure() # Figura No. 7
        xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
        cmap = plt.get_cmap('jet')
        k_map = kFy_mat[:, 1:nc_y, int(nc_z/2)].transpose()
        plt.contourf(ypp, xpp, k_map, 250, cmap=cmap, linewidths = 0.75)
        v = np.linspace(k_map.min(), k_map.max(), 10, endpoint=True)
        plt.colorbar(ticks=v, format='%f')
        plt.title('Distribución de Permeabilidad en la Fractura Natural Y')
        plt.xlabel('Coor Y')
        plt.ylabel('Coor X')
        plt.grid
        plt.savefig(nombre_clave + '_7_PermeNFYxy3.png', dpi=1000)
    
    perme_mat = np.zeros((nc_x, nc_y, int(nc_z/2)))
    for i in range(nc_x):
        for j in range(nc_y):
            for k in range(int(nc_z/2)):
                
                perme_mat[i, j, k] = fiF_mat[i, j, (k + int(nc_z/2))]
    
    f=open(nombre_clave + '_' + nombre + '3.txt','ab') # 'per1_' + str(j) + '.txt'
    for j in range(nc_y):
        
        np.savetxt(f, perme_mat[:, j, :], fmt='%f')
        np.savetxt(f, np.array([3]), fmt='%i')
    f.close()
    
    plt.figure() # Figura No. 8
    xpp, zpp = np.meshgrid(xc_vec, zc_vec) # xpp = x pa' plot
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1, :].transpose()
    plt.contourf(xpp, zpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor X')
    plt.ylabel('Coor Z')
    plt.grid
    plt.savefig(nombre_clave + '_8_' + nombre + 'NFRxz3.png', dpi=1000)
    
    plt.figure() # Figura No. 9
    xpp, ypp = np.meshgrid(xc_vec, yc_vec[1:nc_y])
    cmap = plt.get_cmap('jet')
    fi_map = fiF_mat[:, 1:nc_y, int(nc_z/2)].transpose()
    plt.contourf(ypp, xpp, fi_map, 250, cmap=cmap, linewidths = 0.75)
    v = np.linspace(fi_map.min(), fi_map.max(), 10, endpoint=True)
    plt.colorbar(ticks=v, format='%f')
    plt.title('Distribución de ' + nombre + ' total en la Fractura Natural')
    plt.xlabel('Coor Y')
    plt.ylabel('Coor X')
    plt.grid
    plt.savefig(nombre_clave + '_9_' + nombre + 'NFRxy3.png', dpi=1000)
    
    return kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec

# @jit
def distribucion_fractal(rw, fir1_g, p0, fractal_option, nc_x, nc_y, nc_z, r_mat, xF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF, wF, ii_vec, jj_vec, kk_vec, D, dfx_entry, dfy_entry, dfz_entry, theta_x_entry, theta_y_entry, theta_z_entry, Lx_entry, Ly_entry, Lz_entry, kxref_entry, kyref_entry, kzref_entry, dsx_entry, dsy_entry, dsz_entry, nombre_clave):
    
    ##### Código de fractal_option
        # fractal_option[0] cero = 0 # Opción de Calculo de Distribución
        #     1 - Esfuerzos
        #     2 - Curvas de nivel
        #     3 - Ambos
        # fractal_option[1] uno = 1 # Con formula
        #     1 - Si
        #     0 - No
        # fractal_option[2] dos = 2 # Tipo formula
        #     1 - Suma
        #     2 - Producto
        # fractal_option[3] tres = 3 # Tipo de identificación
        #     1 - Simple
        #     2 - Newthon-Raphson
        # fractal_option[4] cuatro = 4 # Aplicar formula
        #     1 - Si
        #     2 - No
    
    nc_xy = nc_x*nc_y
    
    if fractal_option[0] == 1: # esfuerzo
        
        # Calculo de distribución inicial de porosidades y permeabilidades por el método que considera caracteristicas de forma de la FH y de los esfuerzos
        fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec = metodoFracturaEsfuerzosKP(rw, p0, nc_x, nc_y, nc_z, r_mat, xF, wF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF)
    elif fractal_option[0] == 2: # curva nivel
        
        # Calculo de distribución inicial de porosidades y permeabilidades por el método de elipses de la fractura hidráulica
        fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec = metodoElipsesKP(p0, nc_x, nc_y, nc_z, r_mat, wF, kref, k_in, firef, fi_in, xF, hF, xc_vec, yc_vec, zc_vec, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF)
    elif fractal_option[0] == 3: # ambos
        
        # Ambos metodos
        fiF_vec, fiF_mat, kFx_vec, kFy_vec, kFz_vec, kFx_mat, kFy_mat, kFz_mat, sigma_vec = methodoDos(rw, p0, nc_x, nc_y, nc_z, r_mat, xF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF, wF)
    
    for i in range(nc_x):
        for k in range(nc_z):
            if (r_mat[i, 0, k] > xF):
                
                if fiF_mat[i, 0, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, 0, k)] = fi_in
                    fiF_mat[i, 0, k] = fi_in
    
    for i in range(nc_x):
        for j in range(1, nc_y):
            for k in range(nc_z):
                
                if fiF_mat[i, j, k] < fir1_g:
                    
                    fiF_vec[CXYZtoCG(nc_xy, nc_x, i, j, k)] = fi_in
                    fiF_mat[i, j, k] = fi_in
    
    if fractal_option[1] == 1: # con formula
        
        # # Identificación de dfx, dfy, dfz, theta_x, theta_y, theta_z
        Lref_entrada = 0.5*wF
        firef_entrada = firef
        sigmaref_entrada = sigmaref
        
        if fractal_option[2] == 1: # SUMA
            
            if fractal_option[3] == 1: # simple
                
                # SIMPLE
                # + # Método simple para calcular theta_x, theta_y, theta_z, dfx, dfy y dfz considerando Lref = 0.5*wF
                Lref = Lrefsigma = Lref_entrada
                dfx, dfy, dfz, theta_x, theta_y, theta_z, kxref, kyref, kzref, firef, inde1, inde2, inde3, inde4, inde5 = simpleParaFrac(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, Lref_entrada, nc_z, nc_x, nc_y, sigma_vec, fiF_vec, 'Sum', -1, 1379, 144, 782, 34)
                # + # Método simple con formula de suma para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
                dsx, dsy, dsz, sigmaref = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec)
                
            elif fractal_option[3] == 2: # newthon raphson
                
                # # RAPHSON
                # No # + # Método Newton Raphson para calcular theta_x, theta_y, theta_z considereando Lref
                kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, aux, inde1, inde2, inde3, inde4, inde5 = newtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref_entrada, D, fiF_mat, fiF_mat[0, 0, int(nc_z/2)], nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, -1, 158, 1181, 1458, 926)
                # # No # * # Mét
                # No # + # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref
                dsx, dsy, dsz, sigmaref, Lrefsigma, aux = newtonSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec, inde5)
            
            Lx = Ly = Lz = Lref
            
            if (dfx_entry != 666):
                
                dfx = dfx_entry
            
            if (dfy_entry != 666):
                
                dfy = dfy_entry
            
            if (dfz_entry != 666):
                
                dfz = dfz_entry
            
            if (theta_x_entry != 666):
                
                theta_x = theta_x_entry
            
            if (theta_y_entry != 666):
                
                theta_y = theta_y_entry
            
            if (theta_z_entry != 666):
                
                theta_z = theta_z_entry
            
            if (Lx_entry != 666):
                
                Lx = Lx_entry
            
            if (Ly_entry != 666):
                
                Ly = Ly_entry
            
            if (Lz_entry != 666):
                
                Lz = Lz_entry
            
            if (kxref_entry != 666):
                
                kxref = kxref_entry
            
            if (kyref_entry != 666):
                
                kyref = kyref_entry
            
            if (kzref_entry != 666):
                
                kzref = kzref_entry
            
            if (dsx_entry != 666):
                
                dsx = dsx_entry
            
            if (dsy_entry != 666):
                
                dsy = dsy_entry
            
            if (dsz_entry != 666):
                
                dsz = dsz_entry
            
            if fractal_option[4] == 1: # usar la formula 
                
                # + # Valores de leyes de potencias
                valores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx, dsy, dsz, sigmaref, Lrefsigma)
                
                # + # Calcula distribución de permeabilidades y porosidades iniciales usando las funciones fractales definidas
                kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec = metodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, kref, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lx, Ly, Lz, firef_entrada, dfx, dfy, dfz, firef, fiF_mat, fiF_vec, 'Porosidad', nombre_clave)
                sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
                aux, aux, aux, aux, aux, aux, sigintoNF_mat, sigma_vec = metodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, kref, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lrefsigma, Lrefsigma, Lrefsigma, sigmaref_entrada, dsx, dsy, dsz, sigmaref, sigintoNF_mat, sigma_vec, 'FactorForma', nombre_clave)
        elif fractal_option[2] == 2: # PRODUCTO
            
            if fractal_option[3] == 1: # simple
                
                # # SIMPLE
                # * # Método simple para calcular theta_x, theta_y, theta_z, dfx, dfy y dfz considerando Lref = 0.5*wF, considerando una porosidad como producto de leyes de potencias de las coordenadas
                Lref = Lrefsigma = Lref_entrada
                inde1 = inde2 = inde3 = inde4 = inde5 = 0
                dfx, dfy, dfz, theta_x, theta_y, theta_z, kxref, kyref, kzref, firef, inde1, inde2, inde3, inde4, inde5 = simpleParaFrac(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, Lref_entrada, nc_z, nc_x, nc_y, sigma_vec, fiF_vec, 'Prod', -1, 1304, 747, 14, 1212) # 1161, 902, 3, 601, 1328
                # * # Método simple con formula de producto para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
                dsx, dsy, dsz, sigmaref = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec)
            elif fractal_option[3] == 2: # newthon raphson
                
                # # RAPHSON
                # No # * # Método Newton Raphson para calcular theta_x, theta_y, theta_z considereando Lref considerando una porosidad como producto de leyes de potencias de las coordenadas
                kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, aux, inde1, inde2, inde3, inde4, inde5 = xnewtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref_entrada, D, fiF_mat, fiF_mat[0, 0, int(nc_z/2)], nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, -1, 436, 896, 1305, 1502)
                # # No # * # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref
                dsx, dsy, dsz, sigmaref, Lrefsigma, aux = newtonSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec, inde5)
            
            Lx = Ly = Lz = Lref
            
            if (dfx_entry != 666):
                
                dfx = dfx_entry
            
            if (dfy_entry != 666):
                
                dfy = dfy_entry
            
            if (dfz_entry != 666):
                
                dfz = dfz_entry
            
            if (theta_x_entry != 666):
                
                theta_x = theta_x_entry
            
            if (theta_y_entry != 666):
                
                theta_y = theta_y_entry
            
            if (theta_z_entry != 666):
                
                theta_z = theta_z_entry
            
            if (Lx_entry != 666):
                
                Lx = Lx_entry
            
            if (Ly_entry != 666):
                
                Ly = Ly_entry
            
            if (Lz_entry != 666):
                
                Lz = Lz_entry
            
            if (kxref_entry != 666):
                
                kxref = kxref_entry
            
            if (kyref_entry != 666):
                
                kyref = kyref_entry
            
            if (kzref_entry != 666):
                
                kzref = kzref_entry
            
            if (dsx_entry != 666):
                
                dsx = dsx_entry
            
            if (dsy_entry != 666):
                
                dsy = dsy_entry
            
            if (dsz_entry != 666):
                
                dsz = dsz_entry
            
            if fractal_option[4] == 1: # usar la formula 
                
                # * # Valores de leyes de potencias considerando una porosidad como producto de leyes de potencias de las coordenadas
                xvalores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx, dsy, dsz, sigmaref, Lrefsigma)
                
                # * # Calcula distribución de permeabilidades y porosidades iniciales usando las funciones fractales definidas considerando una porosidad como producto de leyes de potencias de las coordenadas
                kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec = xmetodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, kref, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lx, Ly, Lz, firef_entrada, dfx, dfy, dfz, firef, fiF_mat, fiF_vec, 'Porosidad', nombre_clave)
                sigintoNF_mat = vectorToArray3D(nc_x, nc_y, nc_z, sigma_vec)
                aux, aux, aux, aux, aux, aux, sigintoNF_mat, sigma_vec = xmetodoFormulasFractales(fir1_g, fi_in, kFx_mat, kFy_mat, kFz_mat, r_mat, kFx_vec, kFy_vec, kFz_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, kref, D, xF, kxref, kyref, kzref, theta_x, theta_y, theta_z, Lrefsigma, Lrefsigma, Lrefsigma, sigmaref_entrada, dsx, dsy, dsz, sigmaref, sigintoNF_mat, sigma_vec, 'FactorForma', nombre_clave)
    
    return kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec, sigma_vec

# @jit
def distribucion_fractal_valores(Sxx, Szz, p0, wF, firef, sigmaref, fractal_option, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, nc_x, nc_y, nc_z, sigma_vec, fiF_vec, r_mat, xF, kref, dfx_entry, dfy_entry, dfz_entry, theta_x_entry, theta_y_entry, theta_z_entry, Lx_entry, Ly_entry, Lz_entry, kxref_entry, kyref_entry, kzref_entry, dsx_entry, dsy_entry, dsz_entry, fractal, celdasVecinasHF_vec): # hF, k_in, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF, nombre_clave, 
    
    # kFx_vec, kFy_vec, kFz_vec, 
    
    ##### Código de fractal_option
        # fractal_option[0] cero = 0 # Opción de Calculo de Distribución
        #     1 - Esfuerzos
        #     2 - Curvas de nivel
        #     3 - Ambos
        # fractal_option[1] uno = 1 # Con formula
        #     1 - Si
        #     0 - No
        # fractal_option[2] dos = 2 # Tipo formula
        #     1 - Suma
        #     2 - Producto
        # fractal_option[3] tres = 3 # Tipo de identificación
        #     1 - Simple
        #     2 - Newthon-Raphson
        # fractal_option[4] cuatro = 4 # Aplicar formula
        #     1 - Si
        #     2 - No
    
    if fractal == 0: # homogeneo
        
        nc_xy = nc_x*nc_y
        ind = celdasVecinasHF_vec[0]
        indx = int(CGtoCX(nc_x, ind))
        indy = int(CGtoCY(nc_xy, nc_x, ind))
        indz = int(CGtoCZ(nc_xy, ind))
        
        print('\n', 'CASO HOMOGÉNEO', '\n')
        print('Permeabilidad en x para la FN = kxx = ', kFx_mat[indx, indy, indz])
        print('Permeabilidad en y para la FN = kyy = ', kFy_mat[indx, indy, indz])
        print('Permeabilidad en z para la FN = kzz = ', kFz_mat[indx, indy, indz])
        print('Porosidad para la FN = fi = ', fiF_vec[ind])
        print('Factor de forma de referencia = sigma_ref = ', sigma_vec[ind], '\n')
    elif fractal == 1: # fractal
        
        if fractal_option[1] == 0:
            
            print('\n', 'CASO GEOMÉTRICO', '\n')
        else:
            
            # # Identificación de dfx, dfy, dfz, theta_x, theta_y, theta_z
            Lref_entrada = 0.5*wF
            # firef_entrada = firef
            # sigmaref_entrada = sigmaref
            
            if fractal_option[2] == 1: # SUMA
                
                if fractal_option[3] == 1: # simple
                    
                    # SIMPLE
                    # + # Método simple para calcular theta_x, theta_y, theta_z, dfx, dfy y dfz considerando Lref = 0.5*wF
                    Lref = Lrefsigma = Lref_entrada
                    dfx, dfy, dfz, theta_x, theta_y, theta_z, kxref, kyref, kzref, firef, inde1, inde2, inde3, inde4, inde5 = simpleParaFrac(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, Lref_entrada, nc_z, nc_x, nc_y, sigma_vec, fiF_vec, 'Sum', -1, 1379, 144, 782, 34)
                    # + # Método simple con formula de suma para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
                    dsx, dsy, dsz, sigmaref = simpleSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec)
                elif fractal_option[3] == 2: # newthon raphson
                    
                    # # RAPHSON
                    # No # + # Método Newton Raphson para calcular theta_x, theta_y, theta_z considereando Lref
                    kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, aux, inde1, inde2, inde3, inde4, inde5 = newtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref_entrada, D, fiF_mat, fiF_mat[0, 0, int(nc_z/2)], nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, -1, 158, 1181, 1458, 926)
                    # # No # * # Mét
                    # No # + # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref
                    dsx, dsy, dsz, sigmaref, Lrefsigma, aux = newtonSigMas(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec, inde5)
                
                Lx = Ly = Lz = Lref
                
                if (dfx_entry != 666):
                    
                    dfx = dfx_entry
                
                if (dfy_entry != 666):
                    
                    dfy = dfy_entry
                
                if (dfz_entry != 666):
                    
                    dfz = dfz_entry
                
                if (theta_x_entry != 666):
                    
                    theta_x = theta_x_entry
                
                if (theta_y_entry != 666):
                    
                    theta_y = theta_y_entry
                
                if (theta_z_entry != 666):
                    
                    theta_z = theta_z_entry
                
                if (Lx_entry != 666):
                    
                    Lx = Lx_entry
                
                if (Ly_entry != 666):
                    
                    Ly = Ly_entry
                
                if (Lz_entry != 666):
                    
                    Lz = Lz_entry
                
                if (kxref_entry != 666):
                    
                    kxref = kxref_entry
                
                if (kyref_entry != 666):
                    
                    kyref = kyref_entry
                
                if (kzref_entry != 666):
                    
                    kzref = kzref_entry
                
                if (dsx_entry != 666):
                    
                    dsx = dsx_entry
                
                if (dsy_entry != 666):
                    
                    dsy = dsy_entry
                
                if (dsz_entry != 666):
                    
                    dsz = dsz_entry
                
                if fractal_option[4] == 1: # usar la formula 
                    
                    # + # Valores de leyes de potencias
                    valores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx, dsy, dsz, sigmaref, Lrefsigma)
            elif fractal_option[2] == 2: # PRODUCTO
                
                if fractal_option[3] == 1: # simple
                    
                    # # SIMPLE
                    # * # Método simple para calcular theta_x, theta_y, theta_z, dfx, dfy y dfz considerando Lref = 0.5*wF, considerando una porosidad como producto de leyes de potencias de las coordenadas
                    Lref = Lrefsigma = Lref_entrada
                    inde1 = inde2 = inde3 = inde4 = inde5 = 0
                    dfx, dfy, dfz, theta_x, theta_y, theta_z, kxref, kyref, kzref, firef, inde1, inde2, inde3, inde4, inde5 = simpleParaFrac(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, Lref_entrada, nc_z, nc_x, nc_y, sigma_vec, fiF_vec, 'Prod', -1, 1304, 747, 14, 1212) # 1161, 902, 3, 601, 1328
                    # * # Método simple con formula de producto para calcular dsx, dsy, dsz y sigref considerando Lref = 0.5*wF
                    dsx, dsy, dsz, sigmaref = simpleSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec)
                elif fractal_option[3] == 2: # newthon raphson
                    
                    # # RAPHSON
                    # No # * # Método Newton Raphson para calcular theta_x, theta_y, theta_z considereando Lref considerando una porosidad como producto de leyes de potencias de las coordenadas
                    kxref, dfx, theta_x, kyref, dfy, theta_y, kzref, dfz, theta_z, firef, Lref, aux, inde1, inde2, inde3, inde4, inde5 = xnewtonTheta(Sxx, Szz, p0, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, Lref_entrada, D, fiF_mat, fiF_mat[0, 0, int(nc_z/2)], nc_x, nc_y, nc_z, r_mat, xF, fiF_vec, -1, 436, 896, 1305, 1502)
                    # # No # * # Método Newton Raphson para calcular dsx, dsy, dsz, sigref y Lref
                    dsx, dsy, dsz, sigmaref, Lrefsigma, aux = newtonSigProd(ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, nc_x, nc_y, nc_z, Lref_entrada, D, inde1, inde2, inde3, inde4, sigma_vec, inde5)
                
                Lx = Ly = Lz = Lref
                
                if (dfx_entry != 666):
                    
                    dfx = dfx_entry
                
                if (dfy_entry != 666):
                    
                    dfy = dfy_entry
                
                if (dfz_entry != 666):
                    
                    dfz = dfz_entry
                
                if (theta_x_entry != 666):
                    
                    theta_x = theta_x_entry
                
                if (theta_y_entry != 666):
                    
                    theta_y = theta_y_entry
                
                if (theta_z_entry != 666):
                    
                    theta_z = theta_z_entry
                
                if (Lx_entry != 666):
                    
                    Lx = Lx_entry
                
                if (Ly_entry != 666):
                    
                    Ly = Ly_entry
                
                if (Lz_entry != 666):
                    
                    Lz = Lz_entry
                
                if (kxref_entry != 666):
                    
                    kxref = kxref_entry
                
                if (kyref_entry != 666):
                    
                    kyref = kyref_entry
                
                if (kzref_entry != 666):
                    
                    kzref = kzref_entry
                
                if (dsx_entry != 666):
                    
                    dsx = dsx_entry
                
                if (dsy_entry != 666):
                    
                    dsy = dsy_entry
                
                if (dsz_entry != 666):
                    
                    dsz = dsz_entry
                
                if fractal_option[4] == 1: # usar la formula 
                    
                    # * # Valores de leyes de potencias considerando una porosidad como producto de leyes de potencias de las coordenadas
                    xvalores_fractales(kxref, kyref, kzref, firef, D, Lx, dfx, theta_x, Ly, dfy, theta_y, Lz, dfz, theta_z, inde1, inde2, inde3, inde4, inde5, dsx, dsy, dsz, sigmaref, Lrefsigma)
    
    return 'miau'

def createPVT(p_base, p_max, no_inter, gamma_g, yN2, yCO2, yH2S, T_F): # Calculo del PVT
    
    pvt_df = pd.DataFrame()
    
    # 1. Se calcula la lista de Presiones { p [psia] }
    aux1_vec = np.zeros(int(no_inter + 1))
    for i in range(int(no_inter + 1)):
        
        aux1_vec[i] = p_base + i*((p_max - p_base)/no_inter)
    
    pvt_df['p'] = aux1_vec
    
    # 2. Calcular Presión Pseudo - crítica { Ppc [psia] }
    Ppc = 678 - 50*(gamma_g - 0.5) - 206.7*yN2 + 440*yCO2 + 606.7*yH2S
    
    # 3. Calcular Presión Pseudo - reducida { Ppr [ ] }
    Ppr = (1/Ppc)*pvt_df['p']
    
    # 4. Calcular Temperatura Pseudo - crítica { Tpr [ ] }
    Tpc = 326 + 315.7*(gamma_g - 0.5) - 240*yN2 - 83.3*yCO2 + 133.3*yH2S
    if Tpc <= 0:
        
        Tpc = 170.491 + 307.344*gamma_g
        Ppc = 709.604 - 58.718*gamma_g
        Ppr = (1/Ppc)*pvt_df['p']
        
    
    # 5. Hacer conversión de la Temperatura del yacimiento de F - > R
    T_R = 460 + T_F
    
    # 6. Calcular Temperatura Pseudo - reducida { Tpr [ ] }
    Tpr = T_R/Tpc
    
    # 7. Calcular ln((miu_g/miu_1)*Tpr) { miu_r [] }
    miu_r = - 2.4621182 + 2.97054714*Ppr - 0.28626405*Ppr**2 + 0.0080542*Ppr**3 + Tpr*(2.80860949 - 3.49803305*Ppr + 0.36037302*Ppr**2 - 0.01044324*Ppr**3) + Tpr**2*( - 0.79338568 + 1.39643306*Ppr - 0.14914493*Ppr**2 + 0.00441016*Ppr**3) + Tpr**3*(0.08393872 - 0.18640885*Ppr + 0.02033679*Ppr**2 - 0.00060958*Ppr**3)
    
    # 8. Calcular Viscosidad de gas sin corregir a 14.7 psia { miu1_HC [cp] }
    miu1_HC = 0.008188 - 0.00615*mt.log10(gamma_g) + (0.00001709 - 0.000002062*gamma_g)*T_F
    
    # 9. Calcular Corrección de N2 para la viscosidad del gas a 14.7 psia { miu1_N2 [cp] }
    miu1_N2 = yN2*(0.00959 + 0.00848*mt.log10(gamma_g))
    
    # 10. Calcular Corrección de CO2 para la viscosidad del gas a 14.7 psia {miu1_O2 [cp] }
    miu1_O2 = yCO2*(0.00624 + 0.00908*mt.log10(gamma_g))
    
    # 11. Calcular Corrección de H2S para la viscosidad del gas a 14.7 psia { miu1_H2S [cp] }
    miu1_H2S = yH2S*(0.00373 + 0.00849*mt.log10(gamma_g))
    
    # 12. Calcular Viscosidad de gas corregida a 14.7 psia (m1) { miuc_g [cp] }
    miu1 = miu1_HC + miu1_N2 + miu1_O2 + miu1_H2S
    
    # 13. Calcular Viscosidades { miu_g [cp] }
    aux1_vec = (miu1/Tpr)*np.exp(miu_r)
    pvt_df['miu'] = aux1_vec
    
    # 14. Calcular B vector { B [ ] }
    B_vec = (0.62 - 0.23*Tpr)*Ppr + ((0.066/(Tpr - 0.86)) - 0.037)*Ppr**2 + (0.032*Ppr**6)/(10**(9*(Tpr - 1)))
    
    # 15. Calcular A, C y D [ ]
    A = 1.39*(Tpr - 0.92)**0.5 - 0.36*Tpr - 0.101
    C = 0.132 - 0.32*mt.log10(Tpr)
    D = 10**(0.3106 - 0.49*Tpr + 0.1824*Tpr**2)
    
    # 16. Calcular el Factor de Compresibilidad Z { [ ] }
    aux1_vec = A + (1 - A)/np.exp(B_vec) + C*Ppr**D
    pvt_df['Z'] = aux1_vec
    
    # 17. Calcular 2p/(miu*Z) { 2pmiuZ [psia/cp] [68947.5729 1/s]}
    pmiuz2 = (2*pvt_df['p'])/(pvt_df['miu']*pvt_df['Z'])
    
    # 18. Calcular Area { Integral [psia^2/cp] [1/poise] }
    Integral = np.zeros(int(no_inter + 1))
    for i in range(1, int(no_inter + 1)):
        
        Integral[i] = 0.5*(pmiuz2[i - 1] + pmiuz2[i])*(pvt_df['p'][i] - pvt_df['p'][i - 1])
        
    # 19. CAlcular Pseudo - presión { m(p) [psia^2/cp] }
    aux1_vec = np.zeros(int(no_inter + 1))
    for i in range(1, int(no_inter + 1)):
        
        aux1_vec[i] = aux1_vec[i - 1] + Integral[i]
    
    pvt_df['m'] = aux1_vec
    
    return pvt_df

def graficasPVT(pvt_df): # Gráficas de las curvas pvt
    
    plt.figure() # Figura No. 42
    plt.plot(pvt_df['p'], pvt_df['miu'], linewidth = 0.5)
    plt.title('PVT: presión vs viscosidad')
    plt.xlabel('presión')
    plt.ylabel('viscosidad')
    plt.grid
    plt.savefig('42_pvsmiu.png', dpi=1000)
    
    plt.figure() # Figura No. 43
    plt.plot(pvt_df['p'], pvt_df['Z'], linewidth = 0.5)
    plt.title('PVT: presión vs factor de compresibilidad')
    plt.xlabel('presión')
    plt.ylabel('factor de compresibilidad')
    plt.grid
    plt.savefig('43_pvsZ.png', dpi=1000)
    
    plt.figure() # Figura No. 44
    plt.plot(pvt_df['p'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: presión vs pseudo presión')
    plt.xlabel('presión')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig('44_pvsm.png', dpi=1000)
    
    plt.figure() # Figura No. 45
    plt.plot(pvt_df['miu'], pvt_df['Z'], linewidth = 0.5)
    plt.title('PVT: viscosidad vs factor de compresibilidad')
    plt.xlabel('viscosidad')
    plt.ylabel('factor de compresibilidad')
    plt.grid
    plt.savefig('45_miuvsZ.png', dpi=1000)
    
    plt.figure() # Figura No. 46
    plt.plot(pvt_df['miu'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: viscosidad vs pseudo presión')
    plt.xlabel('viscosidad')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig('46_miuvsm.png', dpi=1000)
    
    plt.figure() # Figura No. 47
    plt.plot(pvt_df['Z'], pvt_df['m'], linewidth = 0.5)
    plt.title('PVT: factor de compresibilidad vs pseudo presión')
    plt.xlabel('factor de compresibilidad')
    plt.ylabel('pseudo presión')
    plt.grid
    plt.savefig('47_Zvsm.png', dpi=1000)
    
    return 'miau'

def funPVT(pvt_df, colC, valC, colE, colS, val): # Interpolación de tabla PVT
    
    # colC = 'p'
    # valC = 4000
    # colE = 'miu'
    # colS = 'Z'
    # val = 1.3

    # pvt_df['p'] = presión[psia]
    # pvt_df['miu'] = viscosidad [cp]
    # pvt_df['Z'] = factor de compresibilidad []
    # pvt_df['m'] = pseudo presión [psia**2/cp]
    
    fil = len(pvt_df[colE])
    (val_min, ind_min) = min((val_min, ind_min) for ind_min, val_min in enumerate(pvt_df[colE]))
    (val_max, ind_max) = max((val_max, ind_max) for ind_max, val_max in enumerate(pvt_df[colE]))
    # print(ind_min, 0, ind_max, fil)
    # print(pvt_df[colS][ind_min], pvt_df[colS][ind_max])
    
    if (val >= val_max):
        
        # print('Caso: 1')
        reply = pvt_df[colS][ind_max]
    elif (val <= val_min):
        
        # print('Caso: 2')
        reply = pvt_df[colS][ind_min]
    else:
        if colE == 'Z':
            if (ind_max != (fil - 1)):
                
                # print('Caso: 3')
                cont_up = ind_max
                while (pvt_df[colE][cont_up] > val) and (cont_up < (fil - 1)):
                    
                    cont_up = cont_up + 1
                
                # print(cont_up, val, pvt_df[colE][cont_up - 1], pvt_df[colE][cont_up], pvt_df[colE][cont_up + 1], cont_up - 1, cont_up + 1)
                x2 = pvt_df[colE][cont_up]
                y2 = pvt_df[colS][cont_up]
                z2 = pvt_df[colC][cont_up]
                if (cont_up != (fil - 1)):
                    if (pvt_df[colE][cont_up - 1] < val):
                        
                        x1 = pvt_df[colE][cont_up - 1]
                        y1 = pvt_df[colS][cont_up - 1]
                        z1 = pvt_df[colC][cont_up - 1]
                    else:
                        
                        x1 = pvt_df[colE][cont_up + 1]
                        y1 = pvt_df[colS][cont_up + 1]
                        z1 = pvt_df[colC][cont_up + 1]
                else:
                    
                    x1 = pvt_df[colE][cont_up - 1]
                    y1 = pvt_df[colS][cont_up - 1]
                    z1 = pvt_df[colC][cont_up - 1]
                
                m = (y2 - y1)/(x2 - x1)
                b = y1 - m*x1
                f1 = m*val + b
                m = (z2 - z1)/(x2 - x1)
                b = z1 - m*x1
                p1 = m*val + b
                # print(x1, x2, y1, y2, f1, p1)
                
                cont_down = ind_max
                while ((pvt_df[colE][cont_down] > val) and (cont_down > 0)):
                    
                    cont_down = cont_down - 1
                    # print(cont_down)
                
                # print(cont_down, val, pvt_df[colE][cont_down], cont_down - 1, cont_down + 1) # , pvt_df[colE][cont_down - 1], pvt_df[colE][cont_down + 1]
                x2 = pvt_df[colE][cont_down]
                y2 = pvt_df[colS][cont_down]
                z2 = pvt_df[colC][cont_down]
                if (cont_down != 0):
                    if (pvt_df[colE][cont_down - 1] < val):
                        
                        x1 = pvt_df[colE][cont_down - 1]
                        y1 = pvt_df[colS][cont_down - 1]
                        z1 = pvt_df[colC][cont_down - 1]
                    else:
                        
                        x1 = pvt_df[colE][cont_down + 1]
                        y1 = pvt_df[colS][cont_down + 1]
                        z1 = pvt_df[colC][cont_down + 1]
                else:
                    
                    x1 = pvt_df[colE][cont_down + 1]
                    y1 = pvt_df[colS][cont_down + 1]
                    z1 = pvt_df[colC][cont_down + 1]
                
                m = (y2 - y1)/(x2 - x1)
                b = y1 - m*x1
                f2 = m*val + b
                m = (z2 - z1)/(x2 - x1)
                b = z1 - m*x1
                p2 = m*val + b
                # print(x1, x2, y1, y2, f2, p2)
                d1 = abs(valC - p1)
                d2 = abs(valC - p2)
                # print(d1, d2)
                if (d1 < d2):
                    
                    reply = f1
                else:
                    
                    reply = f2
            elif (ind_min != 0):
                
                # print('Caso: 4')
                cont_up = ind_min
                while (pvt_df[colE][cont_up] < val) and (cont_up < (fil - 1)):
                    
                    cont_up = cont_up + 1
                
                # print(cont_up, val, pvt_df[colE][cont_up - 1], pvt_df[colE][cont_up], pvt_df[colE][cont_up + 1], cont_up - 1, cont_up + 1)
                x2 = pvt_df[colE][cont_up]
                y2 = pvt_df[colS][cont_up]
                z2 = pvt_df[colC][cont_up]
                if (cont_up != (fil - 1)):
                    if (pvt_df[colE][cont_up - 1] < val):
                        
                        x1 = pvt_df[colE][cont_up - 1]
                        y1 = pvt_df[colS][cont_up - 1]
                        z1 = pvt_df[colC][cont_up - 1]
                    else:
                        
                        x1 = pvt_df[colE][cont_up + 1]
                        y1 = pvt_df[colS][cont_up + 1]
                        z1 = pvt_df[colC][cont_up + 1]
                else:
                    
                    x1 = pvt_df[colE][cont_up - 1]
                    y1 = pvt_df[colS][cont_up - 1]
                    z1 = pvt_df[colC][cont_up - 1]
                
                m = (y2 - y1)/(x2 - x1)
                b = y1 - m*x1
                f1 = m*val + b
                m = (z2 - z1)/(x2 - x1)
                b = z1 - m*x1
                p1 = m*val + b
                # print(x1, x2, y1, y2, f1, p1)
                
                cont_down = ind_min
                while ((pvt_df[colE][cont_down] < val) and (cont_down > 0)):
                    
                    cont_down = cont_down - 1
                    # print(cont_down)
                
                # print(cont_down, val, pvt_df[colE][cont_down], cont_down - 1, cont_down + 1) # , pvt_df[colE][cont_down - 1], pvt_df[colE][cont_down + 1]
                x2 = pvt_df[colE][cont_down]
                y2 = pvt_df[colS][cont_down]
                z2 = pvt_df[colC][cont_down]
                if (cont_down != 0):
                    if (pvt_df[colE][cont_down - 1] < val):
                        
                        x1 = pvt_df[colE][cont_down - 1]
                        y1 = pvt_df[colS][cont_down - 1]
                        z1 = pvt_df[colC][cont_down - 1]
                    else:
                        
                        x1 = pvt_df[colE][cont_down + 1]
                        y1 = pvt_df[colS][cont_down + 1]
                        z1 = pvt_df[colC][cont_down + 1]
                else:
                    
                    x1 = pvt_df[colE][cont_down + 1]
                    y1 = pvt_df[colS][cont_down + 1]
                    z1 = pvt_df[colC][cont_down + 1]
                
                m = (y2 - y1)/(x2 - x1)
                b = y1 - m*x1
                f2 = m*val + b
                m = (z2 - z1)/(x2 - x1)
                b = z1 - m*x1
                p2 = m*val + b
                # print(x1, x2, y1, y2, f2, p2)
                
                d1 = abs(valC - p1)
                d2 = abs(valC - p2)
                # print(d1, d2)
                if (d1 < d2):
                    
                    reply = f1
                else:
                    
                    reply = f2
            else:
                
                # print('Caso: 5')
                conta = 0
                while (pvt_df[colE][conta] < val) and (conta < (fil - 1)):
                    
                    conta = conta + 1
                
                # print(conta, val, pvt_df[colE][conta - 1], pvt_df[colE][conta], pvt_df[colE][conta + 1], conta - 1, conta + 1)
                x2 = pvt_df[colE][conta]
                y2 = pvt_df[colS][conta]
                z2 = pvt_df[colC][conta]
                if (conta == (fil - 1)):
                    
                    x1 = pvt_df[colE][conta - 1]
                    y1 = pvt_df[colS][conta - 1]
                    z1 = pvt_df[colC][conta - 1]
                elif (conta == 0):
                    
                    x1 = pvt_df[colE][conta + 1]
                    y1 = pvt_df[colS][conta + 1]
                    z1 = pvt_df[colC][conta + 1]
                else:
                    if (pvt_df[colE][conta - 1] < val):
                        
                        x1 = pvt_df[colE][conta - 1]
                        y1 = pvt_df[colS][conta - 1]
                        z1 = pvt_df[colC][conta - 1]
                    else:
                        
                        x1 = pvt_df[colE][conta + 1]
                        y1 = pvt_df[colS][conta + 1]
                        z1 = pvt_df[colC][conta + 1]
                
                m = (y2 - y1)/(x2 - x1)
                b = y1 - m*x1
                f1 = m*val + b
                m = (z2 - z1)/(x2 - x1)
                b = z1 - m*x1
                p1 = m*val + b
                # print(x1, x2, y1, y2, f1, p1)
                reply = f1
        else:
            
            aux_vec = pvt_df[colE]
            aux_vec = np.append(aux_vec, val)
            aux_vec.sort()
            ind = np.where(aux_vec == val) # regresa el indice
            ind = ind[0]
            ind = ind[0]
            
            x2 = pvt_df[colE][ind]
            y2 = pvt_df[colS][ind]
            
            x1 = pvt_df[colE][ind - 1]
            y1 = pvt_df[colS][ind - 1]
            
            m = (y2 - y1)/(x2 - x1)
            b = y1 - m*x1
            reply = m*val + b
    
    return reply

def densidad(pvt_df, gamma_g, T_F, valP, valmp): # Función que regresa el valor de la densidad par0a determinado valor de p
    
    # La unidades del valor de densidad es [lbm/ft3] [(psia*s2)/ft2]
    
    MMair = 28.96443 # [gr/mol]
    R = 8.314472 # [J/(mol*K)]
    
    T_K = (5/9)*(T_F - 32) + 273.15
    Z = funPVT(pvt_df, 'p', valP, 'm', 'Z', valmp)
    den = (0.0000928192976515725*gamma_g*MMair*valP)/(Z*R*T_K)
    
    return den

def Bg(pvt_df, T_F, valP): # Función que regresa el valor de el Gas formation volume factor para determinado valor de p
    
    # La unidades del valor de Gas formation volume factor son [RB/scf]
    
    T_R = 460 + T_F
    Z = funPVT(pvt_df, 'p', valP, 'p', 'Z', valP)
    val = 0.00503676*Z*T_R/valP
    
    return val

def noRe(pvt_df, gamma_g, T_F, q, are, diam, val_p, val_mp): # Función que calcula el número de Reynolds, valor adimensional usando pseudo presion [], q esta en [ft3/día]
    
    # Re < 2000 es flujo laminar
    # 2000 < Re < 4000 es flujo de transición
    # Re > 4000 es Flujo turbulento
    
    den = densidad(pvt_df, gamma_g, T_F, val_p, val_mp)
    miu = funPVT(pvt_df, 'p', val_p, 'm', 'miu', val_mp)
    
    reply = (79.8004315972222*q*diam*den)/(are*miu)
    
    return reply

def sigmaFun(Lx, Ly, Lz): # Factor de forma de un paralelepipedo Kazemi
    
    return 2*((1/Lx**2) + (1/Ly**2) + (1/Lz**2))

def finuma1(ccv, fir1_g, a1_g, fii_g, mpnuma1, mpn): # Correlación geomecánica para fi
    
    finuma1_val = fir1_g + (fii_g - fir1_g)*mt.exp((a1_g*(mpnuma1 - mpn))/ccv)
    
    return finuma1_val

def knuma1(ccv, c1_g, fir1_g, a1_g, fii_g, ki_g, mpnuma1, mpn): # Correlación geomecánica para k
    
    finuma1_val = fir1_g + (fii_g - fir1_g)*mt.exp((a1_g*(mpnuma1 - mpn))/ccv)
    
    knuma1_val = ki_g*mt.exp(c1_g*((finuma1_val/fii_g) - 1))
    
    return knuma1_val

def rdek(tau, k, fi): # Calculo de los radios de la matriz orgánica e inorgánica a partir de su permeabilidad
    
    return (0.000000000986923*8*k*tau)/fi

def facPermeabilidadAparente(pvt_df, gamma_g, T_F, alpr, r, val_pA, val_mA, val_miu): # Calculo del factor para corregir la permeabilidad aparente

    val_p = funPVT(pvt_df, 'p', val_pA, 'm', 'p', val_mA)
    val_Z = funPVT(pvt_df, 'p', val_pA, 'm', 'Z', val_mA)
    
    dp = 0.1625
    
    p2 = val_p + dp
    p1 = val_p - dp
    z2 = funPVT(pvt_df, 'p', val_pA, 'p', 'Z', p2)
    z1 = funPVT(pvt_df, 'p', val_pA, 'p', 'Z', p1)
    
    val_cg = (1/val_p) - (1/val_Z)*((z2 - z1)/(p2 - p1)) # cg(pvt_df, val_pA, val_mA)
    
    MMair = 28.96443 # [gr/mol]
    R = 8.314472 # [J/(mol*K)]
    
    T_K = (5/9)*(T_F - 32) + 273.15
    
    aux1 = val_miu/r
    aux2 = (2/alpr) - 1
    aux3 = (8*mt.pi*R*T_K)/(gamma_g*MMair)
    
    lamda = (4.58649598116365E-06*val_miu*((mt.pi*val_Z*R*T_K)/(2*gamma_g*MMair))**0.5)/val_p
    
    kn = lamda/r # noKnudsen(pvt_df, gamma_g, T_F, r, val_pA, val_mA)
    
    alpha = (128*mt.atan(4*kn**0.4))/(15*mt.pi**2)
    
    val_facD = ((1 + alpha*kn)/(1 + kn))*(1 + ((4*kn)/(1 + kn))) # facDarcy(pvt_df, gamma_g, T_F, r, val_pA, val_mA)
    
    val_b = 4.58649598116365E-06*aux1*aux2*aux3**0.5 # bKlinkenberg(pvt_df, gamma_g, T_F, alpr, r, val_pA, val_mA)
    
    val_DK = 31.6227766016838*(8/r)*(2/3)*((8*val_Z*R*T_K)/(mt.pi*gamma_g*MMair))**0.5 # DKprima(pvt_df, gamma_g, T_F, r, val_pA, val_mA)
    
    val_facK = 1/(1 + (1/kn)) # facKnudsen(pvt_df, gamma_g, T_F, r, val_pA, val_mA)
    
    val_viscousSlipF = val_facD + (val_b/val_p) # viscousSlipF(pvt_df, gamma_g, T_F, alpr, r, val_pA, val_mA)
    
    val_knudsenF = 1.45037680789469E-07*val_cg*val_miu*val_DK*val_facK # knudsenF(pvt_df, gamma_g, T_F, r, val_pA, val_mA)
    
    return val_knudsenF + val_viscousSlipF

def qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB): # Función general que calcula la transmisibilidad y gasto de flujo entre un medio poroso A a otro B
    
    if val_kA == 0:
        
        aux = 0
    else:
    
        val_miuA = funPVT(pvt_df, 'p', val_pA, 'm', 'miu', val_mA)
        aux = (3769804211.15134*val_V*sigmaA*val_sigma*val_kA*(val_mA - val_mB))/(ccv*val_miuA)
    
    return aux

def q_for(pvt_df, gamma_g, T_F, c_beta, ccv, deltax, val_k, val_fi, val_p, mp_ime1, val_mp, mp_ima1): # Calcula gasto de la ecuación de Forcchaimer considerando pseudo presión
    
    den = densidad(pvt_df, gamma_g, T_F, val_p, val_mp)
    miu = funPVT(pvt_df, 'p', val_p, 'm', 'miu', val_mp)
    
    sols = []
    
    a = ccv*((55010587567860500*c_beta*den)/(val_k**1.25*val_fi**0.75))
    b = ccv*((13652986.87*miu)/val_k)
    c = 595707029856*((mp_ima1 - mp_ime1)/deltax)
    
    if a == 0:
        
        q_darcy = -c/b
        sols.append(q_darcy)
    else:
        
        d = (b**2) - (4*a*c) 
        if (d >= 0):
            
            sol1 = (-b - mt.sqrt(d))/(2*a)
            if (sol1 >= 0):
                
                sols.append(sol1)
            
            sol2 = (-b + mt.sqrt(d))/(2*a)
            if (sol2 >= 0):
                
                sols.append(sol2)
        
        a = -a
        b = -b
        d = (b**2) - (4*a*c) 
        if (d >= 0):
            
            sol1 = (-b - mt.sqrt(d))/(2*a)
            if (sol1 > 0):
                
                sols.append(-sol1)
            
            sol2 = (-b + mt.sqrt(d))/(2*a)
            if (sol2 > 0):
                
                sols.append(-sol2)
    
    ind_aux = int(len(sols)*ran.random())
    if len(sols) > 1:
        
        print('Forcchaimer, ind: ', ind_aux, ', soluciones: ', sols)
    
    # print(mp_ime1, val_mp, mp_ima1, a, b, c, sols[ind_aux])
    return sols[ind_aux]

def qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpF_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFvec, dlvec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio): # Calculo de gasto usando Forcchaimer considerando media ala ya sea + 1/2 o - 1/2
    
    if coordenada == 1:
        
        menos = vXme1(nc_x, ind)
        if menos == ind:
            
            aux = vXma1(nc_x, ind)
        else:
            
            aux = vXme1(nc_x, menos)
        
        if caso == 0:
            
            # Caso ime1/2
            i0 = validacFH(celdasHF_vec, aux)
            i1 = validacFH(celdasHF_vec, menos)
            i2 = ind # validacFH(celdasHF_vec, ind)
            i3 = validacFH(celdasHF_vec, vXma1(nc_x, ind))
        elif caso == 1:
            
            # Caso ima1/2
            i0 = validacFH(celdasHF_vec, menos)
            i1 = ind # validacFH(celdasHF_vec, ind)
            i2 = validacFH(celdasHF_vec, vXma1(nc_x, ind))
            i3 = validacFH(celdasHF_vec, vXma1(nc_x, vXma1(nc_x, ind)))
        
        if i1 < 0 or i2 < 0:
            
            flujo = 0
        else:
            
            flujo = 1
            delta = dlvec[CGtoCX(nc_x, i2)] + dlvec[CGtoCX(nc_x, i1)]
            val_del = dlvec[CGtoCX(nc_x, ind)]
    elif coordenada == 2:
        
        menos = vYme1(nc_xy, nc_x, ind)
        if menos == ind:
            
            aux = vYma1(nc_xy, nc_x, nc_y, ind)
        else:
            
            aux = vYme1(nc_xy, nc_x, menos)
        
        if caso == 0:
            
            # Caso ime1/2
            i0 = validacFH(celdasHF_vec, aux)
            i1 = validacFH(celdasHF_vec, menos)
            i2 = ind # validacFH(celdasHF_vec, ind)
            i3 = validacFH(celdasHF_vec, vYma1(nc_xy, nc_x, nc_y, ind))
        elif caso == 1:
            
            # Caso ima1/2
            i0 = validacFH(celdasHF_vec, menos)
            i1 = ind # validacFH(celdasHF_vec, ind)
            i2 = validacFH(celdasHF_vec, vYma1(nc_xy, nc_x, nc_y, ind))
            i3 = validacFH(celdasHF_vec, vYma1(nc_xy, nc_x, nc_y, vYma1(nc_xy, nc_x, nc_y, ind)))
        
        if i1 < 0 or i2 < 0:
            
            flujo = 0
        else:
            
            flujo = 1
            delta = dlvec[CGtoCY(nc_xy, nc_x, i2)] + dlvec[CGtoCY(nc_xy, nc_x, i1)]
            val_del = dlvec[CGtoCY(nc_xy, nc_x, ind)]
    elif coordenada == 3:
        if caso == 0:
            
            # Caso ime1/2
            i0 = validacFH(celdasHF_vec, vZme1(nc_xy, vZme1(nc_xy, ind)))
            i1 = validacFH(celdasHF_vec, vZme1(nc_xy, ind))
            i2 = ind # validacFH(celdasHF_vec, ind)
            i3 = validacFH(celdasHF_vec, vZma1(nc_xy, nc_z, ind))
        elif caso == 1:
            
            # Caso ima1/2
            i0 = validacFH(celdasHF_vec, vZme1(nc_xy, ind))
            i1 = ind # validacFH(celdasHF_vec, ind)
            i2 = validacFH(celdasHF_vec, vZma1(nc_xy, nc_z, ind))
            i3 = validacFH(celdasHF_vec, vZma1(nc_xy, nc_z, vZma1(nc_xy, nc_z, ind)))
        
        if i1 < 0 or i2 < 0 or kFvec[i2] == 0 or kFvec[i1] == 0 or mpF_vec[i2] < 2 or mpF_vec[i1] < 2:
            
            flujo = 0
        else:
            
            flujo = 1
            delta = dlvec[CGtoCZ(nc_xy, i2)] + dlvec[CGtoCZ(nc_xy, i1)]
            val_del = dlvec[CGtoCZ(nc_xy, ind)]
    
    if flujo == 0:
        
        aux = 0
    else:
        
        m2 = 0.5*(mpF_vec[i2] + mpF_vec[i1]) + cambio*(variable_cambio == i2 or variable_cambio == i1)*(variable_porosidad == 0)
        
        if i0 == -1:
            
            m1 = mpF_vec[i1] + cambio*(variable_cambio == i1)*(variable_porosidad == 0)
        else:
            
            m1 = 0.5*(mpF_vec[i1] + mpF_vec[i0]) + cambio*(variable_cambio == i1)*(variable_porosidad == 0)
        
        if i3 == -1:
            
            m3 = mpF_vec[i2] + cambio*(variable_cambio == i2)*(variable_porosidad == 0)
        else:
            
            m3 = 0.5*(mpF_vec[i3] + mpF_vec[i2]) + cambio*(variable_cambio == i2)*(variable_porosidad == 0)
        
        mpn = 0.5*(mpFn_vec[i1] + mpFn_vec[i2])
        
        fiFp = 0.5*(fiF_vec[i2] + fiF_vec[i1])
        fiFmed = finuma1(ccv, fir1_g, a1_g, fiFp, m2, mpn)
        
        kFp = 0.5*(kFvec[i2] + kFvec[i1])
        kFmed = knuma1(ccv, c1_g, fir1_g, a1_g, fiFp, kFp, m2, mpn)
        
        aux = ((86400*val_V)/val_del)*q_for(pvt_df, gamma_g, T_F, c_beta, ccv, delta, kFmed, fiFmed, val_p, m1, m2, m3) # 
    
    return aux

def almaFH(ccv, val_c, delta_t, val_V, val_fi, val_mpn, val_mpnu): # Función que calcula el término de Almacenacimiento tanto para la ecuación de FH como FN
    
    if val_mpnu < 2:
        
        aux = 0
    else:
        
        aux = (595707029856*val_V*val_fi*val_c*(val_mpnu - val_mpn))/(ccv*delta_t)
    
    return aux

def F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio): # Función de residuos de la Fractura Hidráulica
    
    # opc = 1 = rosa
    # opc = 2 = camacho

    nc_xy = nc_x*nc_y
    val_c = ct_HF
    val_V = V_vec[ind]
    val_p = pF_vec[ind]
    
    # Gasto forcchaimer para x a i + 1/2
    coordenada = 1 # x = 1, y = 2, z = 3
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T1 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFx_vec, dxl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto forcchaimer para x a i - 1/2
    coordenada = 1 # x = 1, y = 2, z = 3
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T2 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFx_vec, dxl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto forcchaimer para y a j + 1/2
    coordenada = 2 # x = 1, y = 2, z = 3
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T3 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFy_vec, dyl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto forcchaimer para y a j - 1/2
    coordenada = 2 # x = 1, y = 2, z = 3
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T4 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFy_vec, dyl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto forcchaimer para z a k + 1/2
    coordenada = 3 # x = 1, y = 2, z = 3
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T5 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFz_vec, dzl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto forcchaimer para z a k - 1/2
    coordenada = 3 # x = 1, y = 2, z = 3
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T6 = qfor_med(c1_g, fir1_g, a1_g, mpFn_vec, pvt_df, gamma_g, T_F, c_beta, ccv, vecinosHF_mat, celdasHF_vec, fiF_vec, mpFnu_vec, nc_xy, nc_x, nc_y, nc_z, val_p, val_V, kFz_vec, dzl_vec, ind, coordenada, caso, variable_cambio, variable_porosidad, cambio)
    
    # Gasto celdas productoras de fractura hidráulica
    if ind == CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) or ind == CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2)):
        
        T7 = q_HF
    else:
        
        T7 = 0
    
    val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 0)
    val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
    
    indi = np.where(celdasHF_vec == ind) # regresa el indice
    indi = indi[0]
    
    # Transferencia A = Fractura Natural a B = Fractura Hidráulica
    T8 = 0
    if val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_NF
        elif opc == 2: # Camacho
            
            sigmaA = 1
        
        for i in range(6):
            if vecinosHF_mat[indi[0], i + 1] > -1:
                
                val_mA = mpFnu_vec[int(vecinosHF_mat[indi[0], i + 1])] + cambio*(variable_cambio == vecinosHF_mat[indi[0], i + 1])*(variable_porosidad == 1)
                if (i + 1) == 1 or (i + 1) == 2:
                    
                    val_sigma = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                    val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[int(vecinosHF_mat[indi[0], i + 1])], kFx_vec[int(vecinosHF_mat[indi[0], i + 1])], val_mA, mpFn_vec[int(vecinosHF_mat[indi[0], i + 1])])
                elif (i + 1) == 3 or (i + 1) == 4:
                    
                    val_sigma = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                    val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[int(vecinosHF_mat[indi[0], i + 1])], kFy_vec[int(vecinosHF_mat[indi[0], i + 1])], val_mA, mpFn_vec[int(vecinosHF_mat[indi[0], i + 1])])
                elif (i + 1) == 5 or (i + 1) == 6:
                    
                    val_sigma = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
                    val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[int(vecinosHF_mat[indi[0], i + 1])], kFz_vec[int(vecinosHF_mat[indi[0], i + 1])], val_mA, mpFn_vec[int(vecinosHF_mat[indi[0], i + 1])])
                
                val_pA = pF_vec[int(vecinosHF_mat[indi[0], i + 1])]
                
                # print(T8)
                T8 += qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    
    # Transferencia A = Matriz Inorgánica a B = Fractura Hidráulica
    T9 = 0
    if val_kB > 0:
        
        if opc == 1:
            
            sigmaA = sigma_in
        elif opc == 2:
            
            sigmaA = 1
        
        for i in range(6):
            if vecinosHF_mat[indi[0], i + 1] > -1:
                if (i + 1) == 1 or (i + 1) == 2:
                    
                    val_sigma = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif (i + 1) == 3 or (i + 1) == 4:
                    
                    val_sigma = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif (i + 1) == 5 or (i + 1) == 6:
                    
                    val_sigma = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
                
                val_kA = kin_vec[int(vecinosHF_mat[indi[0], i + 1])]
                if val_kA > 0:
                    
                    val_mA = mpinnu_vec[int(vecinosHF_mat[indi[0], i + 1])] + cambio*(variable_cambio == vecinosHF_mat[indi[0], i + 1])*(variable_porosidad == 2)
                    val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[int(vecinosHF_mat[indi[0], i + 1])], val_kA, val_mA, mpinn_vec[int(vecinosHF_mat[indi[0], i + 1])])
                    val_pA = pin_vec[int(vecinosHF_mat[indi[0], i + 1])]
                    
                    # print(T9)
                    T9 += qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
                else:
                    
                    T9 += 0
    
    # Transferencia A = Matriz Orgánica a B = Fractura Hidráulica
    T10 = 0
    if val_kB > 0:
        
        if opc == 1:
            
            sigmaA = sigma_org
        elif opc == 2:
            
            sigmaA = 1
        
        for i in range(6):
            if vecinosHF_mat[indi[0], i + 1] > -1:
                if (i + 1) == 1 or (i + 1) == 2:
                    
                    val_sigma = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif (i + 1) == 3 or (i + 1) == 4:
                    
                    val_sigma = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif (i + 1) == 5 or (i + 1) == 6:
                    
                    val_sigma = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
                
                val_kA = korg_vec[int(vecinosHF_mat[indi[0], i + 1])]
                if val_kA > 0:
                    
                    val_mA = mporgnu_vec[int(vecinosHF_mat[indi[0], i + 1])] + cambio*(variable_cambio == vecinosHF_mat[indi[0], i + 1])*(variable_porosidad == 3)
                    val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[int(vecinosHF_mat[indi[0], i + 1])], val_kA, val_mA, mporgn_vec[int(vecinosHF_mat[indi[0], i + 1])])
                    val_pA = porg_vec[int(vecinosHF_mat[indi[0], i + 1])]
                    
                    # print(T10)
                    T10 += qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
                else:
                    
                    T10 += 0
    
    # Termino de Almacenamiento
    val_mpn = mpFn_vec[ind]
    val_mpnu = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 0)
    val_fi = finuma1(ccv, fir1_g, a1_g, fiF_vec[ind], val_mpnu, val_mpn)
    T11 = almaFH(ccv, val_c, delta_t, val_V, val_fi, val_mpn, val_mpnu)
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 - T7 + T8 + T9 + T10 - T11
    # if fractal == 0:
        
    #     auxE = T1 - T2 + T3 - T4 + T5 - T6 - T7 + T8 + T9 + T10 - T11
        
    #     if ind == 2380 or ind == 2142: # cambio != 0 and seimprime == 1:
            
    #         print('Zona1FH: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, - T7, T8, T9, T10, - T11)
    # else:
        
    #     auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 + T9 + T10 - T11
        
    #     if cambio != 0 and seimprime == 1:
            
    #         print('Zona1FH: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, T9, T10, - T11)
    
    return auxE

# @jit
def sumaCaputo(lista_dt, m0, nc_t, err, alpha, mpFnu_vec): # Función de integral de Caputo como sumatoria iterativa
    
    # if mpFn_mat.ndim == 1:
        
    #     mpFnu_vec = mpFn_mat
    #     mpinnu_vec = mpinn_mat
    #     mporgnu_vec = mporgn_mat
    # else:
        
    #     mpFnu_vec = mpFn_mat[mpFn_mat.shape[0] - 1, :]
    #     mpinnu_vec = mpinn_mat[mpFn_mat.shape[0] - 1, :]
    #     mporgnu_vec = mporgn_mat[mpFn_mat.shape[0] - 1, :]
    mpFn_mat = np.random.randint(int(m0), size=(7, nc_t))
    # print(mpFn_mat)
    # a = mpFn_mat[1, :]
    # print(a)
    # print(mpFn_mat.shape[0])
    dt_vec = np.random.randint(9, size=6) + 1
    # print(dt_vec)
    # print(dt_vec)
    # print(celdasMatriz_vec)
    
    delta_t = err
    
    ind = 21
    vec_m = mpFnu_vec
    mat_m = mpFn_mat
    orden = alpha - 1
    
    l = 0
    if mat_m.ndim == 1:
        
        respuesta = (((l + 1)**(1 - orden) - l**(1 - orden))/delta_t**orden)*(vec_m[ind] - mat_m[ind])
        # print(l, respuesta)
    else:
        
        respuesta = (((l + 1)**(1 - orden) - l**(1 - orden))/delta_t**orden)*(vec_m[ind] - mat_m[mat_m.shape[0] - 1, ind])
        # print(l, respuesta)
        for i in range(mat_m.shape[0] - 1):
            
            l = i + 1
            aux = (((l + 1)**(1 - orden) - l**(1 - orden))/dt_vec[dt_vec.shape[0] - 1 - i]**orden)*(mat_m[mat_m.shape[0] - 1 - i, ind] - mat_m[mat_m.shape[0] - 2 - i, ind])
            respuesta += aux
            # print(l, respuesta, dt_vec[len(dt_vec) - 1 - i], len(dt_vec) - 1 - i)

    plt.figure()
    x = 0.01*np.arange(500)
    y = (x + 1)**(1 - orden) - x**(1 - orden)
    plt.plot(x, y, label="alpha - 1")
    orden = alpha
    y = (x + 1)**(1 - orden) - x**(1 - orden)
    plt.plot(x, y, label="alpha")
    plt.legend()
    plt.title('f(x) = (x + 1)**(1 - orden) - x**(1 - orden)')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid
    plt.savefig('fAuxCaputo.png', dpi=1000)
    
    return respuesta

def fAdel(orden, x): # Función auxiliar para integral de Caputo
    
    return (x + 1)**(1 - orden) - x**(1 - orden)

def Caputo(lista_dt, vec_suma, vec_mn, vec_mnu, suma_dt, conta_t, delta_t, orden, ind, cambio, variable_cambio): # Función que calcula la integral de Caputo en diferencias finitas
    
    aux = (1/delta_t**orden)*(vec_mnu[ind] + cambio*(variable_cambio == ind) - vec_mn[ind])
    
    if conta_t > 0:
        
        for i in range(len(lista_dt)):
            
            aux += (((i + 2)**(1 - orden) - (i + 1)**(1 - orden))/lista_dt[i]**orden)*(vec_suma[len(lista_dt) - i, ind] - vec_suma[len(lista_dt) - 1 - i, ind])
	    
    return (1/mt.gamma(2 - orden))*aux

def TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambio): # Función que calcula la media ala de la Transmisibilidad por el cambio de pseudo presión para las funciones de residuos de Fractura Natural, Matriz Inorgánica y Matriz Orgánica
    
    nc_xy = nc_x*nc_y
    
    if coordenada == 1: # x
        
        coorind = int(CGtoCX(nc_x, ind))
        if caso == 0: # Caso ime1/2
            
            i0 = vXme1(nc_x, ind)
            i1 = ind
        elif caso == 1: # Caso ima1/2
            
            i0 = ind
            i1 = vXma1(nc_x, ind)
    elif coordenada == 2: # y
        
        coorind = int(CGtoCY(nc_xy, nc_x, ind))
        if caso == 0: # Caso ime1/2
            
            i0 = vYme1(nc_xy, nc_x, ind)
            i1 = ind
        elif caso == 1: # Caso ima1/2
            
            i0 = ind
            i1 = vYma1(nc_xy, nc_x, nc_y, ind)
    elif coordenada == 3: # z
        
        coorind = int(CGtoCZ(nc_xy, ind))
        if caso == 0: # Caso ime1/2
            
            i0 = vZme1(nc_xy, ind)
            i1 = ind
        elif caso == 1: # Caso ima1/2
            
            i0 = ind
            i1 = vZma1(nc_xy, nc_z, ind)
    
    if i0 < 0 or i1 < 0 or vec_k[i0] == 0 or vec_k[i1] == 0 or vec_mnu[i0] < 2 or vec_mnu[i1] < 2:
        
        aux = 0
    else:
        
        dtprom = delta_t # (suma_dt + delta_t)/(conta_t + 1)
        val_d = vec_dlados[coorind]
        if caso == 1:
            
            val_dmed = vec_dcentros[coorind]
        elif caso == 0:
            
            val_dmed = vec_dcentros[coorind - 1]
        
        dU = Caputo(lista_dt, vec_suma, vec_mn, vec_mnu, suma_dt, conta_t, delta_t, orden, i1, cambio, variable_cambio) - Caputo(lista_dt, vec_suma, vec_mn, vec_mnu, suma_dt, conta_t, delta_t, orden, i0, cambio, variable_cambio)
        val_p = 0.5*(vec_p[i0] + vec_p[i1])
        val_mp = 0.5*(vec_mnu[i0] + vec_mnu[i1]) + cambio*(variable_cambio == i0 or variable_cambio == i1)
        miu = funPVT(pvt_df, 'p', val_p, 'm', 'miu', val_mp)
        mnp = 0.5*(vec_mn[i0] + vec_mn[i1])
        kvp = 0.5*(vec_k[i0] + vec_k[i1])
        fivp = 0.5*(vec_fi[i0] + vec_fi[i1])
        val_kk = knuma1(ccv, c1_g, fir1_g, a1_g, fivp, kvp, val_mp, mnp)
        
        if fac != 1:
            if val_kk > 0:
                
                val_fifi = finuma1(ccv, fir1_g, a1_g, fivp, val_mp, mnp)
                rporo = rdek(tau, val_kk, val_fifi)
                fac = facPermeabilidadAparente(pvt_df, gamma_g, T_F, alpr, rporo, val_p, val_mp, miu)
            else:
                
                fac = 1
        
        val_k = val_kk*fac
        aux = (3769804211.15134*dtprom**orden*val_V*val_k*dU)/(ccv*val_d*val_dmed*miu)
    
    return aux

def almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambio):
    
    if vec_mnu[ind] < 2 or vec_fi[ind] == 0:
        
        aux = 0
    else:
        
        val_mp = vec_mnu[ind] + cambio*(variable_cambio == ind)
        dtprom = delta_t # (suma_dt + delta_t)/(conta_t + 1)
        val_fi = finuma1(ccv, fir1_g, a1_g, vec_fi[ind], val_mp, vec_mn[ind])
        dC = Caputo(lista_dt, vec_suma, vec_mn, vec_mnu, suma_dt, conta_t, delta_t, orden, ind, cambio, variable_cambio)
        
        aux = (595707029856*dtprom**(orden - 1)*val_V*val_fi*val_c*dC)/ccv
    
    return aux

def F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de las Fracturas Naturales en la Matriz Exterior
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mpFnu_vec
    vec_mn = mpFn_vec
    vec_suma = sumamF_vec
    vec_p = pF_vec
    vec_fi = fiF_vec
    val_c = ct_NF
    
    val_V = V_vec[ind]
    fac = 1 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_NF - 1
    cambioNF = cambio*(variable_porosidad == 1)
    
    coordenada = 1 # x = 1, y = 2, z = 3
    vec_k = kFx_vec
    vec_dcentros = dxc_vec
    vec_dlados = dxl_vec
    # TpordU coordenada x ala ima1/2
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    # TpordU coordenada x ala ime1/2
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    coordenada = 2 # x = 1, y = 2, z = 3
    vec_k = kFy_vec
    vec_dcentros = dyc_vec
    vec_dlados = dyl_vec
    # TpordU coordenada y ala ima1/2
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    # TpordU coordenada y ala ime1/2
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    coordenada = 3 # x = 1, y = 2, z = 3
    vec_k = kFz_vec
    vec_dcentros = dzc_vec
    vec_dlados = dzl_vec
    # TpordU coordenada z ala ima1/2
    caso = 1 # ime1/2 = 0, ima1/2 = 1
    T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    # TpordU coordenada z ala ime1/2
    caso = 0 # ime1/2 = 0, ima1/2 = 1
    T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    
    val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
    val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
    
    # Transferencia A = Matriz Inorganica a B = Fracturas Naturales
    val_kA = kin_vec[ind]
    if val_kA > 0 and val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_in
            val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
        elif opc == 2: # Camacho
            
            sigmaA = 1
            val_sigma = sigma_vec[ind]
        
        val_mA = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[ind], val_kA, val_mA, mpinn_vec[ind])
        val_pA = pin_vec[ind]
        T7 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    else:
        
        T7 = 0
    
    # Transferencia A = Matriz Orgánica a B = Fracturas Naturales
    val_kA = korg_vec[ind]
    if val_kA > 0 and val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_org
            val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
        elif opc == 2: # Camacho
            
            sigmaA = 1
            val_sigma = sigma_vec[ind]
        
        val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
        val_pA = porg_vec[ind]
        T8 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    else:
        
        T8 = 0
    
    # Transferencia A = Fracturas Naturales a B = Fractura Hidráulica
    # T9 = 0
    
    # ALmacenamiento
    orden = alpha_NF
    T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioNF)
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 - T10
    # if cambio != 0 and seimprime == 1:
        
    #     print('Zona3NF: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, - T10)
    
    return auxE

def F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de la Matriz Inorgánica en la Matriz Exterior
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mpinnu_vec
    vec_mn = mpinn_vec
    vec_suma = sumamin_vec
    vec_p = pin_vec
    vec_fi = fiin_vec
    vec_k = kin_vec
    val_c = ct_in
    
    val_V = V_vec[ind]
    fac = 0 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_in - 1
    cambioin = cambio*(variable_porosidad == 2)
    
    if modelo == 1 or modelo == 3:
        
        coordenada = 1 # x = 1, y = 2, z = 3
        vec_dcentros = dxc_vec
        vec_dlados = dxl_vec
        # TpordU coordenada x ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        
        # TpordU coordenada x ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        
        coordenada = 2 # x = 1, y = 2, z = 3
        vec_dcentros = dyc_vec
        vec_dlados = dyl_vec
        # TpordU coordenada y ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        
        # TpordU coordenada y ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        
        coordenada = 3 # x = 1, y = 2, z = 3
        vec_dcentros = dzc_vec
        vec_dlados = dzl_vec
        # TpordU coordenada z ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        
        # TpordU coordenada z ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
    else:
        
        T1 = T2 = T3 = T4 = T5 = T6 = 0
    
    if modelo == 1 or modelo == 2 or modelo == 3:
        
        val_mB = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
        
        # Transferencia A = Matriz Orgánica a B = Matriz Inorgánica
        val_kA = korg_vec[ind]
        val_kB = kin_vec[ind]
        if val_kA > 0 and val_kB > 0:
            
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_orgtoin
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T7 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T7 = 0
        
        # Transferencia A = Matriz Inorgánica a B = Fractura Hidráulica
        # T8 = 0
        
        # Transferencia A = Matriz Inorganica a B = Fracturas Naturales
        val_kA = kin_vec[ind]
        val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
            if opc == 1: # Rosa
                
                sigmaA = sigma_in
                val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_vec[ind]
            
            val_mA = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[ind], val_kA, val_mA, mpinn_vec[ind])
            val_pA = pin_vec[ind]
            T9 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T9 = 0
        
        # ALmacenamiento
        orden = alpha_in
        T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioin)
    else:
        
        T7 = T9 = T10 = 0
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 - T9 - T10
    # if modelo == 1:
        
    #     if fractal == 0:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 - T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona3in:', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, -T9, - T10)
    #     else:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona3in:', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T9, - T10)
    # elif modelo == 2:
        
    #     if fractal == 0:
            
    #         auxE = T7 - T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona3in:', ind, variable_cambio, T7, -T9, - T10)
    #     else:
            
    #         auxE = T7 + T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona3in:', ind, variable_cambio, T7, T9, - T10)
    
    return auxE

def auxLang(m_L, val_m): # Función auxiliar para calcular la desorción con la Isoterma de Langmuir
    
    return val_m/(m_L + val_m)

def Langmuir(lista_dt, vec_suma, orden, fir1_g, a1_g, pvt_df, V_L, p_L, m_L, ccv, suma_dt, conta_t, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, alpha_org, delta_t, ind, variable_cambio, cambio, val_k): # Función que calcula el termino de desorción de Langmuir que considera la integral temporal fraccional usando la definición de Caputo
    
    if val_k != 0:
        
        if mporgnu_vec[ind] < 2:
            
            aux = 0
        else:
            
            val_mnu = mporgnu_vec[ind] + cambio*(variable_cambio == ind) # **
            val_mn = mporgn_vec[ind]
            
            aux = (1/delta_t**alpha_org)*((val_mnu/(m_L + val_mnu)) - (val_mn/(m_L + val_mn)))
            
            if conta_t > 0:
                
                for i in range(len(lista_dt)):
                    
                    aux += (((i + 2)**(1 - orden) - (i + 1)**(1 - orden))/lista_dt[i]**orden)*((vec_suma[len(lista_dt) - i, ind]/(m_L + vec_suma[len(lista_dt) - i, ind])) - (vec_suma[len(lista_dt) - 1 - i, ind]/(m_L + vec_suma[len(lista_dt) - 1 - i, ind])))
            
            dtprom = delta_t # (suma_dt + delta_t)/(conta_t + 1)dtprom = delta_t # (suma_dt + delta_t)/(conta_t + 1)
            aux = dtprom**(alpha_org - 1)*V_L*(1 - fiorg_vec[ind])*(1/mt.gamma(2 - alpha_org))*aux
    
    else:
        
        aux = 0
    
    return aux

def F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de la Matriz Orgánica en la Matriz Exterior
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mporgnu_vec
    vec_mn = mporgn_vec
    vec_suma = sumamorg_vec
    vec_p = porg_vec
    vec_fi = fiorg_vec
    vec_k = korg_vec
    val_c = ct_org
    
    val_V = V_vec[ind]
    fac = 0 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_org - 1
    cambioorg = cambio*(variable_porosidad == 3)
    
    if modelo == 1 or modelo == 5:
        
        coordenada = 1 # x = 1, y = 2, z = 3
        vec_dcentros = dxc_vec
        vec_dlados = dxl_vec
        # TpordU coordenada x ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        
        # TpordU coordenada x ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        
        coordenada = 2 # x = 1, y = 2, z = 3
        vec_dcentros = dyc_vec
        vec_dlados = dyl_vec
        # TpordU coordenada y ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        
        # TpordU coordenada y ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        
        coordenada = 3 # x = 1, y = 2, z = 3
        vec_dcentros = dzc_vec
        vec_dlados = dzl_vec
        # TpordU coordenada z ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        
        # TpordU coordenada z ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
    else:
        
        T1 = T2 = T3 = T4 = T5 = T6 = 0
    
    if modelo == 1 or modelo == 4 or modelo == 5:
        
        # Transferencia A = Matriz Orgánica a B = Fractura Hidráulica
        # T7 = 0
        
        # Transferencia A = Matriz Orgánica a B = Fracturas Naturales
        val_kA = korg_vec[ind]
        val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_vec[ind]
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T8 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T8 = 0
        
        # Transferencia A = Matriz Orgánica a B = Matriz Inorgánica
        val_kA = korg_vec[ind]
        val_kB = kin_vec[ind]
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma = sigmaFun(dxl_vec[int(CGtoCX(nc_x, ind))], dyl_vec[int(CGtoCY(nc_xy, nc_x, ind))], dzl_vec[int(CGtoCZ(nc_xy, ind))])
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_orgtoin
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T9 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T9 = 0
        
        # ALmacenamiento
        orden = alpha_org
        T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioorg)
        
        # Termino de adsorpción - desorpción de Langmuir
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], korg_vec[ind], val_mA, mporgn_vec[ind])
        T11 = Langmuir(lista_dt, vec_suma, orden, fir1_g, a1_g, pvt_df, V_L, p_L, m_L, ccv, suma_dt, conta_t, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, alpha_org, delta_t, ind, variable_cambio, cambioorg, val_kA)
    else:
        
        T8 = T9 = T10 = T11 = 0
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 - T8 - T9 - T10 + T11
    # if modelo == 1:
        
    #     if fractal == 0:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 - T8 - T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona3org: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, - T8, - T9, - T10, T11)
    #     else:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T8 + T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona3org: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T8, T9, - T10, T11)
    # elif modelo == 2:
        
    #     if fractal == 0:
            
    #         auxE = - T8 - T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona3org: ', ind, variable_cambio, - T8, - T9, - T10, T11)
    #     else:
            
    #         auxE = T8 + T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona3org: ', ind, variable_cambio, T8, T9, - T10, T11)
    
    return auxE

# @jit
def F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de las Fracturas Naturales en la zona vecina a la Fractura Hidráulica
    
    indi = np.where(celdasVecinasHF_vec == ind) # regresa el indice
    indi = indi[0]
    indi = indi[0]
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mpFnu_vec
    vec_mn = mpFn_vec
    vec_suma = sumamF_vec
    vec_p = pF_vec
    vec_fi = fiF_vec
    val_c = ct_NF
    
    val_V = V_vec[ind]
    fac = 1 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_NF - 1
    cambioNF = cambio*(variable_porosidad == 1)
    
    coordenada = 1 # x = 1, y = 2, z = 3
    vec_k = kFx_vec
    vec_dcentros = dxc_vec
    vec_dlados = dxl_vec
    
    if tJveHF_mat[indi, 1] > -1:
        
        # TpordU coordenada x ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else:
        
        T1 = 0
    
    if tJveHF_mat[indi, 0] > -1:
        
        # TpordU coordenada x ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else:
        
        T2 = 0
    
    coordenada = 2 # x = 1, y = 2, z = 3
    vec_k = kFy_vec
    vec_dcentros = dyc_vec
    vec_dlados = dyl_vec
    
    if tJveHF_mat[indi, 3] > -1:
        
        # TpordU coordenada y ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else:
        
        T3 = 0
    
    if tJveHF_mat[indi, 2] > -1:
        
        # TpordU coordenada y ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else:
        
        T4 = 0
    
    coordenada = 3 # x = 1, y = 2, z = 3
    vec_k = kFz_vec
    vec_dcentros = dzc_vec
    vec_dlados = dzl_vec
    
    if tJveHF_mat[indi, 5] > -1:
        
        # TpordU coordenada z ala ima1/2
        caso = 1 # ime1/2 = 0, ima1/2 = 1
        T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else: 
        
        T5 = 0
    
    if tJveHF_mat[indi, 4] > -1:
        
        # TpordU coordenada z ala ime1/2
        caso = 0 # ime1/2 = 0, ima1/2 = 1
        T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioNF)
    else:
        
        T6 = 0
    
    sigR = 0 # , , 
    for i in range(6):
        if tJveHF_mat[indi, i] > -1:
            if i == 0 or i == 1:
                
                sigR += (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
            elif i == 2 or i == 3:
                
                sigR += (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
            elif i == 4 or i == 5:
                
                sigR += (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
        elif tJveHF_mat[indi, i] == -2:
            if i == 0 or i == 1:
                
                sigHF = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                kkHF = kFx_vec[ind]
            elif i == 2 or i == 3:
                
                sigHF = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                kkHF = kFy_vec[ind]
            elif i == 4 or i == 5:
                
                sigHF = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
                kkHF = kFz_vec[ind]
        # print(sigR, sigHF)
    
    val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
    val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
    
    # Transferencia A = Matriz Inorganica a B = Fracturas Naturales
    val_kA = kin_vec[ind]
    if val_kA > 0 and val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_in
            val_sigma = sigR
        elif opc == 2: # Camacho
            
            sigmaA = 1
            val_sigma = sigma_vec[ind]
        
        val_mA = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[ind], val_kA, val_mA, mpinn_vec[ind])
        val_pA = pin_vec[ind]
        T7 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    else:
        
        T7 = 0
    
    # Transferencia A = Matriz Orgánica a B = Fracturas Naturales
    val_kA = korg_vec[ind]
    if val_kA > 0 and val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_org
            val_sigma = sigR
        elif opc == 2: # Camacho
            
            sigmaA = 1
            val_sigma = sigma_vec[ind]
        
        val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
        val_pA = porg_vec[ind]
        T8 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    else:
        
        T8 = 0
    
    # Transferencia A = Fracturas Naturales a B = Fractura Hidráulica
    val_mB = mpFnu_vec[int(tJveHF_mat[indi, 6])] + cambio*(variable_cambio == int(tJveHF_mat[indi, 6]))*(variable_porosidad == 0)
    val_kB = 1*(kFx_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFy_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFz_vec[int(tJveHF_mat[indi, 6])] > 0)
    if val_kB > 0:
        
        if opc == 1: # Rosa
            
            sigmaA = sigma_NF
        elif opc == 2: # Camacho
            
            sigmaA = 1
        
        val_sigma = sigHF
        val_mA = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[ind], kkHF, val_mA, mpFn_vec[ind])
        val_pA = pF_vec[ind]
        T9 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
    else:
        
        T9 = 0
    
    # ALmacenamiento
    orden = alpha_NF
    T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioNF)
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 - T9 - T10
    # if fractal == 0:
        
    #     auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 - T9 - T10
        
    #     if cambio != 0 and seimprime == 1:
            
    #         print('Zona2NF: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, - T9, - T10)
    # else:
        
    #     auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 + T9 - T10
        
    #     if cambio != 0 and seimprime == 1:
            
    #         print('Zona2NF: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, T9, - T10)
    
    return auxE

# @jit
def F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de la Matriz Inorgánica en la zona vecina a la Fractura Hidráulica
    
    indi = np.where(celdasVecinasHF_vec == ind) # regresa el indice
    indi = indi[0]
    indi = indi[0]
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mpinnu_vec
    vec_mn = mpinn_vec
    vec_suma = sumamin_vec
    vec_p = pin_vec
    vec_fi = fiin_vec
    vec_k = kin_vec
    val_c = ct_in
    
    val_V = V_vec[ind]
    fac = 0 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_in - 1
    cambioin = cambio*(variable_porosidad == 2)
    
    if modelo == 1 or modelo == 3:
        
        coordenada = 1 # x = 1, y = 2, z = 3
        vec_dcentros = dxc_vec
        vec_dlados = dxl_vec
        
        if tJveHF_mat[indi, 1] > -1:
            
            # TpordU coordenada x ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else:
            
            T1 = 0
        
        if tJveHF_mat[indi, 0] > -1:
            
            # TpordU coordenada x ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else:
            
            T2 = 0
        
        coordenada = 2 # x = 1, y = 2, z = 3
        vec_dcentros = dyc_vec
        vec_dlados = dyl_vec
        
        if tJveHF_mat[indi, 3] > -1:
            
            # TpordU coordenada y ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else:
            
            T3 = 0
        
        if tJveHF_mat[indi, 2] > -1:
            
            # TpordU coordenada y ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else:
            
            T4 = 0
        
        coordenada = 3 # x = 1, y = 2, z = 3
        vec_dcentros = dzc_vec
        vec_dlados = dzl_vec
        
        if tJveHF_mat[indi, 5] > -1:
            
            # TpordU coordenada z ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else: 
            
            T5 = 0
        
        if tJveHF_mat[indi, 4] > -1:
            
            # TpordU coordenada z ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioin)
        else:
            
            T6 = 0
    else:
        
        T1 = T2 = T3 = T4 = T5 = T6 = 0
    
    if modelo == 1 or modelo == 2 or modelo == 3:
        
        sigR = 0 # , , 
        for i in range(6):
            if tJveHF_mat[indi, i] > -1:
                if i == 0 or i == 1:
                    
                    sigR += (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif i == 2 or i == 3:
                    
                    sigR += (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif i == 4 or i == 5:
                    
                    sigR += (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
            elif tJveHF_mat[indi, i] == -2:
                if i == 0 or i == 1:
                    
                    sigHF = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif i == 2 or i == 3:
                    
                    sigHF = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif i == 4 or i == 5:
                    
                    sigHF = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
        
        val_mB = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
        val_kB = kin_vec[ind]
        # Transferencia A = Matriz Orgánica a B = Matriz Inorgánica
        val_kA = korg_vec[ind]
        if val_kA > 0 and val_kB > 0:
            
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma = sigR
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = (5/6)*sigma_orgtoin
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T7 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T7 = 0
        
        # Transferencia A = Matriz Inorgánica a B = Fractura Hidráulica
        val_kA = kin_vec[ind]
        val_kB = 1*(kFx_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFy_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFz_vec[int(tJveHF_mat[indi, 6])] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[int(tJveHF_mat[indi, 6])] + cambio*(variable_cambio == int(tJveHF_mat[indi, 6]))*(variable_porosidad == 0)
            if opc == 1:
                
                sigmaA = sigma_in
            elif opc == 2:
                
                sigmaA = 1
            
            val_sigma =  sigHF
            val_mA = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[ind], val_kA, val_mA, mpinn_vec[ind])
            val_pA = pin_vec[ind]
            T8 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T8 = 0
        
        # Transferencia A = Matriz Inorganica a B = Fracturas Naturales
        val_kA = kin_vec[ind]
        val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
            if opc == 1: # Rosa
                
                sigmaA = sigma_in
                val_sigma = sigR
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_vec[ind]
            
            val_mA = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[ind], val_kA, val_mA, mpinn_vec[ind])
            val_pA = pin_vec[ind]
            T9 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T9 = 0
        
        # ALmacenamiento
        orden = alpha_in
        T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioin)
    else:
        
        T7 = T8 = T9 = T10 = 0
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 - T8 - T9 - T10
    # if modelo == 1:
        
    #     if fractal == 0:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 - T8 - T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona2in:', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, - T8, - T9, - T10)
    #     else:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 + T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona2in:', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, T9, - T10)
    # elif modelo == 2:
        
    #     if fractal == 0:
            
    #         auxE = T7 - T8 - T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona2in:', ind, variable_cambio, T7, - T8, - T9, - T10)
    #     else:
            
    #         auxE = T7 + T8 + T9 - T10
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('zona2in:', ind, variable_cambio, T7, T8, T9, - T10)
    
    return auxE

# @jit
def F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec): # Función de residuos de la Matriz Orgánica en la zona vecina a la Fractura Hidráulica
    
    indi = np.where(celdasVecinasHF_vec == ind) # regresa el indice
    indi = indi[0]
    indi = indi[0]
    
    nc_xy = nc_x*nc_y
    
    vec_mnu = mporgnu_vec
    vec_mn = mporgn_vec
    vec_suma = sumamorg_vec
    vec_p = porg_vec
    vec_fi = fiorg_vec
    vec_k = korg_vec
    val_c = ct_org
    
    val_V = V_vec[ind]
    fac = 0 # 1 = si es Fractura Natural y 0 = Matriz Inorgánica y Orgánica
    
    orden = alpha_org - 1
    cambioorg = cambio*(variable_porosidad == 3)
    
    if modelo == 1 or modelo == 5:
        
        coordenada = 1 # x = 1, y = 2, z = 3
        vec_dcentros = dxc_vec
        vec_dlados = dxl_vec
        
        if tJveHF_mat[indi, 1] > -1:
            
            # TpordU coordenada x ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T1 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else:
            
            T1 = 0
        
        if tJveHF_mat[indi, 0] > -1:
            
            # TpordU coordenada x ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T2 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else:
            
            T2 = 0
        
        coordenada = 2 # x = 1, y = 2, z = 3
        vec_dcentros = dyc_vec
        vec_dlados = dyl_vec
        
        if tJveHF_mat[indi, 3] > -1:
            
            # TpordU coordenada y ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T3 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else:
            
            T3 = 0
        
        if tJveHF_mat[indi, 2] > -1:
            
            # TpordU coordenada y ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T4 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else:
            
            T4 = 0
        
        coordenada = 3 # x = 1, y = 2, z = 3
        vec_dcentros = dzc_vec
        vec_dlados = dzl_vec
        
        if tJveHF_mat[indi, 5] > -1:
            
            # TpordU coordenada z ala ima1/2
            caso = 1 # ime1/2 = 0, ima1/2 = 1
            T5 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else: 
            
            T5 = 0
        
        if tJveHF_mat[indi, 4] > -1:
            
            # TpordU coordenada z ala ime1/2
            caso = 0 # ime1/2 = 0, ima1/2 = 1
            T6 = TpordU(lista_dt, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, alpr, tau, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, vec_dlados, vec_dcentros, vec_fi, vec_p, vec_suma, vec_mn, vec_mnu, val_V, orden, delta_t, fac, ind, coordenada, vec_k, caso, variable_cambio, cambioorg)
        else:
            
            T6 = 0
    else:
        
        T1 = T2 = T3 = T4 = T5 = T6 = 0
    
    if modelo == 1 or modelo == 4 or modelo == 5:
        
        sigR = 0 # , , 
        for i in range(6):
            if tJveHF_mat[indi, i] > -1:
                if i == 0 or i == 1:
                    
                    sigR += (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif i == 2 or i == 3:
                    
                    sigR += (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif i == 4 or i == 5:
                    
                    sigR += (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
            elif tJveHF_mat[indi, i] == -2:
                if i == 0 or i == 1:
                    
                    sigHF = (1/val_V)*(Ayz_vec[ind]/dxl_vec[CGtoCX(nc_x, ind)])
                elif i == 2 or i == 3:
                    
                    sigHF = (1/val_V)*(Axz_vec[ind]/dyl_vec[CGtoCY(nc_xy, nc_x, ind)])
                elif i == 4 or i == 5:
                    
                    sigHF = (1/val_V)*(Axy_vec[ind]/dzl_vec[CGtoCZ(nc_xy, ind)])
        
        # Transferencia A = Matriz Orgánica a B = Fractura Hidráulica
        val_kA = korg_vec[ind]
        val_kB = 1*(kFx_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFy_vec[int(tJveHF_mat[indi, 6])] > 0)*(kFz_vec[int(tJveHF_mat[indi, 6])] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[int(tJveHF_mat[indi, 6])] + cambio*(variable_cambio == int(tJveHF_mat[indi, 6]))*(variable_porosidad == 0)
            if opc == 1:
                
                sigmaA = sigma_org
            elif opc == 2:
                
                sigmaA = 1
            
            val_sigma = sigHF
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T7 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T7 = 0
        
        # Transferencia A = Matriz Orgánica a B = Fracturas Naturales
        val_kA = korg_vec[ind]
        val_kB = 1*(kFx_vec[ind] > 0)*(kFy_vec[ind] > 0)*(kFz_vec[ind] > 0)
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpFnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 1)
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma =  sigR
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = sigma_vec[ind]
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T8 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T8 = 0
        
        # Transferencia A = Matriz Orgánica a B = Matriz Inorgánica
        val_kA = korg_vec[ind]
        val_kB = kin_vec[ind]
        if val_kA > 0 and val_kB > 0:
            
            val_mB = mpinnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 2)
            if opc == 1: # Rosa
                
                sigmaA = sigma_org
                val_sigma = sigR
            elif opc == 2: # Camacho
                
                sigmaA = 1
                val_sigma = (5/6)*sigma_orgtoin
            
            val_mA = mporgnu_vec[ind] + cambio*(variable_cambio == ind)*(variable_porosidad == 3)
            val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], val_kA, val_mA, mporgn_vec[ind])
            val_pA = porg_vec[ind]
            T9 = qAtoB(pvt_df, ccv, val_V, val_sigma, sigmaA, val_kA, val_pA, val_mA, val_mB)
        else:
            
            T9 = 0
        
        # ALmacenamiento
        orden = alpha_org
        T10 = almacenamiento(lista_dt, fir1_g, a1_g, ccv, suma_dt, conta_t, vec_fi, vec_suma, vec_mn, vec_mnu, val_V, orden, val_c, delta_t, ind, variable_cambio, cambioorg)
        
        # Termino de adsorpción - desorpción de Langmuir
        val_kA = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[ind], korg_vec[ind], val_mA, mporgn_vec[ind])
        T11 = Langmuir(lista_dt, vec_suma, orden, fir1_g, a1_g, pvt_df, V_L, p_L, m_L, ccv, suma_dt, conta_t, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, alpha_org, delta_t, ind, variable_cambio, cambioorg, val_kA)
    else:
        
        T7 = T8 = T9 = T10 = T11 = 0
    
    auxE = T1 - T2 + T3 - T4 + T5 - T6 - T7 - T8 - T9 - T10 + T11
    # if modelo == 1:
        
    #     if fractal == 0:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 - T7 - T8 - T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona2org: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, - T7, - T8, - T9, - T10, T11)
    #     else:
            
    #         auxE = T1 - T2 + T3 - T4 + T5 - T6 + T7 + T8 + T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona2org: ', ind, variable_cambio, T1, - T2, T3, - T4, T5, - T6, T7, T8, T9, - T10, T11)
    # elif modelo == 2:
        
    #     if fractal == 0:
            
    #         auxE = - T7 - T8 - T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona2org: ', ind, variable_cambio, - T7, - T8, - T9, - T10, T11)
    #     else:
            
    #         auxE = T7 + T8 + T9 - T10 + T11
            
    #         if cambio != 0 and seimprime == 1:
                
    #             print('Zona2org: ', ind, variable_cambio, T7, T8, T9, - T10, T11)
    
    return auxE

def agg(variable_porosidad): # Da el indice de acuerdo a la porosidad
    
    if variable_porosidad == 0 or variable_porosidad == 1:
        
        aux = 0
    elif variable_porosidad == 2:
        
        aux = 1
    elif variable_porosidad == 3:
        
        aux = 2
    
    return aux

# @jit
def vectorResiduos(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec): # Construcción de vector de residuos
    
    seimprime = 0
    cambio = 0
    nc_t = nc_x*nc_y*nc_z
    F_vec = np.zeros(3*nc_t)
    
    # zona = 0
    
    # res_mat = np.empty((0, 5))
    variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        variable_cambio = ind
        aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[3*ind + agg(variable_porosidad)] = aux
        # res_mat = np.append(res_mat, np.array([[ind, zona, variable_porosidad, 3*ind + agg(variable_porosidad), aux]]), axis=0)
    
    # np.savetxt('rosa.csv', res_mat, delimiter=',', fmt='%f')
    
    return F_vec

# @jit
def vectorResiduosDosIN(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec): # Construcción de vector de residuos

    seimprime = 0
    cambio = 0
    nc_t = nc_x*nc_y*nc_z
    F_vec = np.zeros(2*nc_t)
    
    # zona = 0
    
    variable_porosidad = 0 #      FH = 0     FN = 1     in = 2
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        variable_cambio = ind
        aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    return F_vec

# @jit
def vectorResiduosDosORG(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec): # Construcción de vector de residuos
    
    seimprime = 0
    cambio = 0
    nc_t = nc_x*nc_y*nc_z
    F_vec = np.zeros(2*nc_t)
    
    # zona = 0
    
    variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        variable_cambio = ind
        aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        F_vec[2*ind + agg(variable_porosidad)] = aux
    
    return F_vec

# @jit
def vectorResiduosUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec): # Construcción de vector de residuos
    
    seimprime = 0
    cambio = 0
    nc_t = nc_x*nc_y*nc_z
    F_vec = np.zeros(nc_t)
    
    # zona = 0
    
    variable_porosidad = 0 #      FH = 0     FN = 1
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        variable_cambio = ind
        aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
        F_vec[ind + agg(variable_porosidad)] = aux
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[ind + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        variable_cambio = ind
        
        variable_porosidad = 1 #      FH = 0     FN = 1
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        F_vec[ind + agg(variable_porosidad)] = aux
    
    return F_vec

# @jit
def matrizJacobiano(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec): # Construcción de Jacobiano
    
    seimprime = 0
    # start = time.time()
    nc_t = nc_x*nc_y*nc_z
    J_mat = np.zeros((3*nc_t, 3*nc_t)) # [fila, columna]
    
    # zona = 0
    ecua_por = 0
    
    # aux_mat = np.empty((0, 6)) # , int
    # aux_mat = np.zeros((3*len(celdasHF_vec), 20))
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        
        # aux_mat[3*i, 0] = ind
        # aux_mat[3*i + 1, 0] = ind
        # aux_mat[3*i + 2, 0] = ind
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(1, 12):
            
            if j != 2 and j != 4 and j != 8 and j != 10:
                
                variable_cambio = int(tJHF_mat[i, j])
                if variable_cambio < 0:
                    
                    aux = 0
                else:
                    
                    aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                    if ind == variable_cambio and aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
                        
                        aux = 1
                    else:
                        
                        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                    J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                    # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
                
                # aux_mat[3*i, j + 1] = variable_porosidad
                # aux_mat[3*i + 1, j + 1] = variable_cambio
                # aux_mat[3*i + 2, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        for j in range(3):
            
            variable_porosidad = j + 1 #      FH = 0     FN = 1     in = 2     org = 3
            for k in range(3):
                
                variable_cambio = int(tJHF_mat[i, 13 + k])
                if variable_cambio < 0:
                    
                    aux = 0
                else:
                    
                    aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                    aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                    J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                    # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
                
                # aux_mat[3*i, 14 + 2*j + k] = variable_porosidad
                # aux_mat[3*i + 1, 14 + 2*j + k] = variable_cambio
                # aux_mat[3*i + 2, 14 + 2*j + k] = aux # 3*variable_cambio + agg(variable_porosidad)
    
    for i in range(len(celdasHF_vec)):
        
        ecua_por = variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        ind = variable_cambio = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = 1
        
        ecua_por = variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        ind = variable_cambio = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = 1
    
    # zona = 1
    
    # start = time.time()
    # aux_mat = np.zeros((9*len(celdasVecinasHF_vec), 11))
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        
        ecua_por = 1
        
        # aux_mat[9*i + 0, 0] = ind
        # aux_mat[9*i + 1, 0] = ecua_por
        # aux_mat[9*i + 2, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 0, j + 1] = variable_porosidad
            # aux_mat[9*i + 1, j + 1] = variable_cambio
            # aux_mat[9*i + 2, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 7] = variable_porosidad
        # aux_mat[9*i + 1, 7] = variable_cambio
        # aux_mat[9*i + 2, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 8] = variable_porosidad
        # aux_mat[9*i + 1, 8] = variable_cambio
        # aux_mat[9*i + 2, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 9] = variable_porosidad
        # aux_mat[9*i + 1, 9] = variable_cambio
        # aux_mat[9*i + 2, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 10] = variable_porosidad
        # aux_mat[9*i + 1, 10] = variable_cambio
        # aux_mat[9*i + 2, 10] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        ecua_por = 2
        
        # aux_mat[9*i + 3, 0] = ind
        # aux_mat[9*i + 4, 0] = ecua_por
        # aux_mat[9*i + 5, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 3, j + 1] = variable_porosidad
            # aux_mat[9*i + 4, j + 1] = variable_cambio
            # aux_mat[9*i + 5, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 7] = variable_porosidad
        # aux_mat[9*i + 4, 7] = variable_cambio
        # aux_mat[9*i + 5, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 8] = variable_porosidad
        # aux_mat[9*i + 4, 8] = variable_cambio
        # aux_mat[9*i + 5, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 9] = variable_porosidad
        # aux_mat[9*i + 4, 9] = variable_cambio
        # aux_mat[9*i + 5, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 10] = variable_porosidad
        # aux_mat[9*i + 4, 10] = variable_cambio
        # aux_mat[9*i + 5, 10] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        ecua_por = 3
        
        # aux_mat[9*i + 6, 0] = ind
        # aux_mat[9*i + 7, 0] = ecua_por
        # aux_mat[9*i + 8, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 6, j + 1] = variable_porosidad
            # aux_mat[9*i + 7, j + 1] = variable_cambio
            # aux_mat[9*i + 8, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 7] = variable_porosidad
        # aux_mat[9*i + 7, 7] = variable_cambio
        # aux_mat[9*i + 8, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 8] = variable_porosidad
        # aux_mat[9*i + 7, 8] = variable_cambio
        # aux_mat[9*i + 8, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 9] = variable_porosidad
        # aux_mat[9*i + 7, 9] = variable_cambio
        # aux_mat[9*i + 8, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 10] = variable_porosidad
        # aux_mat[9*i + 7, 10] = variable_cambio
        # aux_mat[9*i + 8, 10] = aux # 3*variable_cambio + agg(variable_porosidad)
    
    # np.savetxt('rosa.csv', aux_mat, delimiter=',', fmt='%f')
    # end = time.time()
    # print('vecina', end - start, 10*5.933109998703003, 10*len(celdasVecinasHF_vec)*(0.003239870071411133 + 0.012964725494384766 + 0.013965606689453125))  
    
    # zona = 2
    
    # start = time.time()
    # aux_mat = np.zeros((9*len(celdasMatriz_vec), 10))
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        
        ecua_por = 1
        
        # aux_mat[9*i + 0, 0] = ind
        # aux_mat[9*i + 1, 0] = ecua_por
        # aux_mat[9*i + 2, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 0, j + 1] = variable_porosidad
            # aux_mat[9*i + 1, j + 1] = variable_cambio
            # aux_mat[9*i + 2, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 7] = variable_porosidad
        # aux_mat[9*i + 1, 7] = variable_cambio
        # aux_mat[9*i + 2, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 8] = variable_porosidad
        # aux_mat[9*i + 1, 8] = variable_cambio
        # aux_mat[9*i + 2, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 0, 9] = variable_porosidad
        # aux_mat[9*i + 1, 9] = variable_cambio
        # aux_mat[9*i + 2, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        ecua_por = 2
        
        # aux_mat[9*i + 3, 0] = ind
        # aux_mat[9*i + 4, 0] = ecua_por
        # aux_mat[9*i + 5, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 3, j + 1] = variable_porosidad
            # aux_mat[9*i + 4, j + 1] = variable_cambio
            # aux_mat[9*i + 5, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 7] = variable_porosidad
        # aux_mat[9*i + 4, 7] = variable_cambio
        # aux_mat[9*i + 5, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 8] = variable_porosidad
        # aux_mat[9*i + 4, 8] = variable_cambio
        # aux_mat[9*i + 5, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 3, 9] = variable_porosidad
        # aux_mat[9*i + 4, 9] = variable_cambio
        # aux_mat[9*i + 5, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        ecua_por = 3
        
        # aux_mat[9*i + 6, 0] = ind
        # aux_mat[9*i + 7, 0] = ecua_por
        # aux_mat[9*i + 8, 0] = 3*ind + agg(ecua_por)
        
        variable_porosidad = 3 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
                J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
                # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
            
            # aux_mat[9*i + 6, j + 1] = variable_porosidad
            # aux_mat[9*i + 7, j + 1] = variable_cambio
            # aux_mat[9*i + 8, j + 1] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_cambio = ind
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[3*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 7] = variable_porosidad
        # aux_mat[9*i + 7, 7] = variable_cambio
        # aux_mat[9*i + 8, 7] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 8] = variable_porosidad
        # aux_mat[9*i + 7, 8] = variable_cambio
        # aux_mat[9*i + 8, 8] = aux # 3*variable_cambio + agg(variable_porosidad)
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[3*ind + agg(ecua_por)])/cambio
        J_mat[3*ind + agg(ecua_por), 3*variable_cambio + agg(variable_porosidad)] = aux
        # aux_mat = np.append(aux_mat, np.array([[ind, ecua_por, variable_cambio, variable_porosidad, zona, aux]]), axis=0)
        # aux_mat[9*i + 6, 9] = variable_porosidad
        # aux_mat[9*i + 7, 9] = variable_cambio
        # aux_mat[9*i + 8, 9] = aux # 3*variable_cambio + agg(variable_porosidad)
    
    # np.savetxt('rosa.csv', aux_mat, delimiter=',', fmt='%f')
    # np.savetxt('rosa.csv', J_mat, delimiter=',', fmt='%f')
    
    # end = time.time()
    # print('externa', end - start, 9*113.25036931037903, 9*len(celdasMatriz_vec)*(0.0029931068420410156 + 0.01636219024658203 + 0.014960527420043945))
    
    return J_mat

# @jit
def matrizJacobianoDosIN(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec): # Construcción de Jacobiano
    
    seimprime = 0
    nc_t = nc_x*nc_y*nc_z
    J_mat = np.zeros((2*nc_t, 2*nc_t)) # [fila, columna]
    
    # zona = 0
    ecua_por = 0
    
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(1, 12):
            
            if j != 2 and j != 4 and j != 8 and j != 10:
                
                variable_cambio = int(tJHF_mat[i, j])
                if variable_cambio < 0:
                    
                    aux = 0
                else:
                    
                    aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                    if ind == variable_cambio and aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
                        
                        aux = 1
                    else:
                        
                        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                    J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for k in range(3):
            
            variable_cambio = int(tJHF_mat[i, 13 + k])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for k in range(3):
            
            variable_cambio = int(tJHF_mat[i, 13 + k])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    for i in range(len(celdasHF_vec)):
        
        ecua_por = variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        ind = variable_cambio = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = 1
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        ecua_por = 2
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        ecua_por = 2
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    return J_mat

# @jit
def matrizJacobianoDosORG(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec): # Construcción de Jacobiano
    
    seimprime = 0
    nc_t = nc_x*nc_y*nc_z
    J_mat = np.zeros((2*nc_t, 2*nc_t)) # [fila, columna]
    
    # zona = 0
    ecua_por = 0
    
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(1, 12):
            
            if j != 2 and j != 4 and j != 8 and j != 10:
                
                variable_cambio = int(tJHF_mat[i, j])
                if variable_cambio < 0:
                    
                    aux = 0
                else:
                    
                    aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                    if ind == variable_cambio and aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
                        
                        aux = 1
                    else:
                        
                        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                    J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for k in range(3):
            
            variable_cambio = int(tJHF_mat[i, 13 + k])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for k in range(3):
            
            variable_cambio = int(tJHF_mat[i, 13 + k])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, 3, cambio)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    for i in range(len(celdasHF_vec)):
        
        ecua_por = variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        ind = variable_cambio = celdasHF_vec[i] # 399 # CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1) # 9
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = 1
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        ecua_por = 2
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        ecua_por = 2
        
        variable_porosidad = 2 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
                J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, 3, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[2*ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = ind
        aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[2*ind + agg(ecua_por)])/cambio
        J_mat[2*ind + agg(ecua_por), 2*variable_cambio + agg(variable_porosidad)] = aux
    
    return J_mat

# @jit
def matrizJacobianoUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec): # Construcción de Jacobiano
    
    seimprime = 0
    nc_t = nc_x*nc_y*nc_z
    
    J_mat = np.zeros((nc_t, nc_t))
    
    # zona = 0
    ecua_por = 0
    
    for i in range(len(celdasHF_vec)):
        
        ind = celdasHF_vec[i]
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(1, 12):
            
            if j != 2 and j != 4 and j != 8 and j != 10:
                
                variable_cambio = int(tJHF_mat[i, j])
                if variable_cambio < 0:
                    
                    aux = 0
                else:
                    
                    aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                    if ind == variable_cambio and aux == 0 and F_vec[ind + agg(ecua_por)] == 0:
                        
                        aux = 1
                    else:
                        
                        aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
                    J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for k in range(3):
            
            variable_cambio = int(tJHF_mat[i, 13 + k])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
                aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
                J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
    
    # zona = 1
    
    for i in range(len(celdasVecinasHF_vec)):
        
        ind = celdasVecinasHF_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJveHF_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
                J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
        J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
        
        variable_porosidad = 0 #      FH = 0     FN = 1     in = 2     org = 3
        variable_cambio = int(tJveHF_mat[i, 6])
        aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
        J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
    
    # zona = 2
    
    for i in range(len(celdasMatriz_vec)):
        
        ind = celdasMatriz_vec[i]
        
        ecua_por = 1
        
        variable_porosidad = 1 #      FH = 0     FN = 1     in = 2     org = 3
        for j in range(6):
            
            variable_cambio = int(tJmatriz_mat[i, j])
            if variable_cambio < 0:
                
                aux = 0
            else:
                
                aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
                aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
                J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
        
        variable_cambio = ind
        aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        if aux == 0 and F_vec[ind + agg(ecua_por)] == 0:
            
            aux = 1
        else:
            
            aux = (aux - F_vec[ind + agg(ecua_por)])/cambio
        J_mat[ind + agg(ecua_por), variable_cambio + agg(variable_porosidad)] = aux
    
    return J_mat

# @jit
def ordenTresToUno(mpFnu_vec, mpinnu_vec, mporgnu_vec): # Ordena el vector de pseudopresiones de los 4 medios
    
    mpnus_vec = np.zeros(3*len(mpFnu_vec))
    
    for i in range(len(mpFnu_vec)):
        
        mpnus_vec[3*i + 0] = mpFnu_vec[i]
        mpnus_vec[3*i + 1] = mpinnu_vec[i]
        mpnus_vec[3*i + 2] = mporgnu_vec[i]
    
    return mpnus_vec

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
def deUnoaDos(mpnus_vec): # Pasa un vector ordenado a tres
    
    nc_t = int(len(mpnus_vec)/2)
    mpFnu_vec = np.zeros(nc_t)
    mpinnu_vec = np.zeros(nc_t)
    
    for i in range(nc_t):
        
        mpFnu_vec[i] = mpnus_vec[2*i + 0]
        mpinnu_vec[i] = mpnus_vec[2*i + 1]
    
    return mpFnu_vec, mpinnu_vec

# @jit
def oneIteration(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, sigma_vec): # Una iteración
    
    nc_t = nc_x*nc_y*nc_z
    nc_xy = nc_x*nc_y
    
    ind = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    fac = 1
    
    if kin_vec[0] == 0 and korg_vec[0] == 0:
        
        F_vec = vectorResiduosUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
        
        J_mat = matrizJacobianoUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
        
        F_vec = -F_vec
        
        dx_vec = linalg.solve(J_mat, F_vec)
        
        dmpinnu_vec = np.zeros(nc_t)
        dmporgnu_vec = np.zeros(nc_t)
        dx_vec = ordenTresToUno(dx_vec, dmpinnu_vec, dmporgnu_vec)
    elif kin_vec[0] == 0:
        
        F_vec = vectorResiduosDosORG(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
        
        J_mat = matrizJacobianoDosORG(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
        
        F_vec = -F_vec
        
        dx_vec = linalg.solve(J_mat, F_vec)
        
        dmpFnu_vec, dmporgnu_vec = deUnoaDos(dx_vec)
        dmpinnu_vec = np.zeros(nc_t)
        dx_vec = ordenTresToUno(dmpFnu_vec, dmpinnu_vec, dmporgnu_vec)
    elif korg_vec[0] == 0:
        
        F_vec = vectorResiduosDosIN(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
        
        J_mat = matrizJacobianoDosIN(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
        
        F_vec = -F_vec
        
        dx_vec = linalg.solve(J_mat, F_vec)
        
        dmpFnu_vec, dmpinnu_vec = deUnoaDos(dx_vec)
        dmporgnu_vec = np.zeros(nc_t)
        dx_vec = ordenTresToUno(dmpFnu_vec, dmpinnu_vec, dmporgnu_vec)
    else:
        
        F_vec = vectorResiduos(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec) # np.random.random(3*nc_t) # 
        
        J_mat = matrizJacobiano(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec) # np.random.random((3*nc_t, 3*nc_t)) # 
        
        F_vec = -F_vec
        
        if delta_t > 0 and delta_t < 0.000694444444444444:
            
            F_vec = (1/86400)*F_vec
            J_mat = (1/86400)*J_mat
        elif delta_t >= 0.000694444444444444 and delta_t < 0.0416666666666667:
            
            F_vec = (1/1440)*F_vec
            J_mat = (1/1440)*J_mat
        elif delta_t >= 0.0416666666666667 and delta_t < 1:
            
            F_vec = (1/24)*F_vec
            J_mat = (1/24)*J_mat
        
        # val_det = linalg.det(J_mat) # tiempo: 4.790834665298462 seg
        # if val_det == 0:
            
        #     dx_vec = np.linalg.lstsq(J_mat, F_vec, rcond=None)[0]
        # else:
            
        #     print('mormal')
        #     dx_vec = linalg.solve(J_mat, F_vec)
        
        dx_vec = linalg.solve(J_mat, F_vec)
    
    dp_norm = np.sum(dx_vec) # linalg.norm(dx_vec)/nc_t
    
    C = J_mat.dot(dx_vec)
    
    if kin_vec[0] == 0 and korg_vec[0] == 0:
        
        if abs(F_vec[ind + agg(0)]/C[ind + agg(0)]) < 2:
            
            fac = F_vec[ind + agg(0)]/C[ind + agg(0)]
    elif kin_vec[0] == 0:
        
        if abs(F_vec[2*ind + agg(0)]/C[2*ind + agg(0)]) < 2:
            
            fac = F_vec[2*ind + agg(0)]/C[2*ind + agg(0)]
    elif korg_vec[0] == 0:
        
        if abs(F_vec[2*ind + agg(0)]/C[2*ind + agg(0)]) < 2:
            
            fac = F_vec[2*ind + agg(0)]/C[2*ind + agg(0)]
    else:
        
        if abs(F_vec[3*ind + agg(0)]/C[3*ind + agg(0)]) < 2:
            
            fac = F_vec[3*ind + agg(0)]/C[3*ind + agg(0)]
    
    mpnus_vec = ordenTresToUno(mpFnu_vec, mpinnu_vec, mporgnu_vec)
    
    mpnus_vec = mpnus_vec + dx_vec
    
    mpFnu_vec, mpinnu_vec, mporgnu_vec = deUnoaTres(mpnus_vec)
    
    if kin_vec[0] == 0 and korg_vec[0] == 0:
        
        F_vec = vectorResiduosUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    elif kin_vec[0] == 0:
        
        F_vec = vectorResiduosDosORG(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    elif korg_vec[0] == 0:
        
        F_vec = vectorResiduosDosIN(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    else:
        
        F_vec = vectorResiduos(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec) # np.random.random(3*nc_t) # 
    
    val_bal = np.sum(F_vec) # abs()
    
    return mpnus_vec, val_bal, dp_norm, fac

# @jit
def suavizado(nc_x, nc_y, nc_z, mpnus_vec):
    
    nc_xy = nc_x*nc_y
    mpnus_copia = mpnus_vec
    
    for i in range(1, nc_x - 2):
    	
        for k in range(1, nc_z - 1):
            
            indema = CXYZtoCG(nc_xy, nc_x, i, 0, k)
            
            ecua_por = 0 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k + 1) + agg(ecua_por)])/5
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
    
    for i in range(1, nc_x - 1):
    	
        for k in range(1, nc_z - 1):
            
            indema = CXYZtoCG(nc_xy, nc_x, i, 1, k)
            
            ecua_por = 1 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 2, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
            
            ecua_por = 2 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 2, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
            
            ecua_por = 3 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 2, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, 0, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
    
    for j in range(2, nc_y - 1):
        
        for k in range(1, nc_z - 1):
            
            indema = CXYZtoCG(nc_xy, nc_x, 0, j, k)
            
            ecua_por = 1 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
            
            ecua_por = 2 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
            
            ecua_por = 3 #      FH = 0     FN = 1     in = 2     org = 3
            auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, 0, j, k + 1) + agg(ecua_por)])/6
            mpnus_copia[3*indema + agg(ecua_por)] = auxval
    
    for i in range(1, nc_x - 1):
        
        for j in range(2, nc_y - 1):
            
            for k in range(1, nc_z - 1):
                
                indema = CXYZtoCG(nc_xy, nc_x, i, j, k)
                
                ecua_por = 1 #      FH = 0     FN = 1     in = 2     org = 3
                auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k + 1) + agg(ecua_por)])/7
                mpnus_copia[3*indema + agg(ecua_por)] = auxval
                
                ecua_por = 2 #      FH = 0     FN = 1     in = 2     org = 3
                auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k + 1) + agg(ecua_por)])/7
                mpnus_copia[3*indema + agg(ecua_por)] = auxval
                
                ecua_por = 3 #      FH = 0     FN = 1     in = 2     org = 3
                auxval = (mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i - 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i + 1, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j - 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j + 1, k) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k - 1) + agg(ecua_por)] + mpnus_vec[3*CXYZtoCG(nc_xy, nc_x, i, j, k + 1) + agg(ecua_por)])/7
                mpnus_copia[3*indema + agg(ecua_por)] = auxval
    
    return mpnus_copia

def impreJac(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec, zona, ecua_por, ind, variable_porosidad, variable_cambio): # Imprime terminos del jacobiano
    
    seimprime = 1
    if zona == 1:
        
        if variable_porosidad == 1:
            
            indi = np.where(celdasHF_vec == variable_cambio)
            indi = indi[0]
            if len(indi) != 0:
                
                variable_porosidad = 0
        
        aux = F_HF(seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, c_beta, ccv, q_HF, sigma_NF, sigma_in, sigma_org, vecinosHF_mat, celdasHF_vec, Axy_vec, Axz_vec, Ayz_vec, dxl_vec, dyl_vec, dzl_vec, nc_x, nc_y, nc_z, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, mpFnu_vec, mpFn_vec, ct_HF, V_vec, delta_t, opc, ind, variable_cambio, variable_porosidad, cambio)
        
        ecua_por = 0
    elif zona == 2:
        
        if variable_porosidad == 1:
            
            indi = np.where(celdasHF_vec == variable_cambio)
            indi = indi[0]
            if len(indi) != 0:
                
                variable_porosidad = 0
        
        if ecua_por == 1:
            
            aux = F_NF_vecina(lista_dt, seimprime, fractal, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_NF, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        elif ecua_por == 2:
            
            aux = F_in_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        elif ecua_por == 3:
            
            aux = F_org_vecina(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, celdasVecinasHF_vec, tJveHF_mat, V_vec, Ayz_vec, Axz_vec, Axy_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
    elif zona == 3:
        
        if ecua_por == 1:
            
            aux = F_NF_ext(lista_dt, seimprime, fiin_vec, mpinn_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, kin_vec, pin_vec, mpinnu_vec, korg_vec, porg_vec, mporgnu_vec, kFx_vec, kFy_vec, kFz_vec, fiF_vec, pF_vec, sumamF_vec, mpFn_vec, mpFnu_vec, ct_NF, alpha_NF, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        elif ecua_por == 2:
            
            aux = F_in_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, fiorg_vec, mporgn_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, sigma_in, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, korg_vec, porg_vec, mporgnu_vec, kin_vec, fiin_vec, pin_vec, sumamin_vec, mpinn_vec, mpinnu_vec, ct_in, alpha_in, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)
        elif ecua_por == 3:
            
            aux = F_org_ext(lista_dt, seimprime, fractal, modelo, kFx_vec, kFy_vec, kFz_vec, kin_vec, c1_g, fir1_g, a1_g, pvt_df, gamma_g, T_F, V_L, p_L, m_L, sigma_org, sigma_orgtoin, alpr, tau, opc, nc_x, nc_y, nc_z, ccv, suma_dt, conta_t, V_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, mpFnu_vec, mpinnu_vec, korg_vec, fiorg_vec, porg_vec, sumamorg_vec, mporgn_vec, mporgnu_vec, ct_org, alpha_org, delta_t, ind, variable_porosidad, variable_cambio, cambio, sigma_vec)

    return aux, ecua_por, variable_porosidad

# @jit
def sistemaIterativo(lista_dt, J_estatus, J_ante, fractal, modelo, m0, mpwf, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, errorF, mpite_mat, nombre_clave, sigma_vec): # Sistema Iterativo para un delta_t dado
    
    nc_t = nc_x*nc_y*nc_z
    nc_xy = nc_x*nc_y
    ind = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    indimagen = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1)
    #print(ind, indimagen)
    aux_mat = np.empty((0, 8))
        
    if kin_vec[0] == 0 and korg_vec[0] == 0:
        
        F_vec = vectorResiduosUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    elif kin_vec[0] == 0:
        
        F_vec = vectorResiduosDosORG(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    elif korg_vec[0] == 0:
        
        F_vec = vectorResiduosDosIN(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
    else:
        
        F_vec = vectorResiduos(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec) # np.random.random(3*nc_t) #
    
    # F_vec = np.random.random(2*nc_t) # 
    val_bal = np.sum(F_vec) # 1: -4317.236910757152
    val_anterior = 100*val_bal
    
    F_anterior = F_vec
    NIT = 0
    NIT_ciclos = 0
    while NIT < 1:
        
        mpnus_vec = ordenTresToUno(mpFnu_vec, mpinnu_vec, mporgnu_vec)
        mpite_mat = np.append(mpite_mat, np.array([mpnus_vec.tolist()]), axis=0)
        
        dp_norm = 115591565521839053000000
        dp_anterior = 1155915655218390530000000000
        while (abs(dp_norm) >= 100*nc_t and abs(dp_norm) < abs(dp_anterior) and abs(val_bal) < abs(val_anterior)) or NIT < 3:
            
            start = time.time()
                        
            #print('InfoPseudo: ', np.average(mpnus_vec), mpwf, mpnus_vec.min(), mpnus_vec.max(), cambio)
            
            if kin_vec[0] == 0 and korg_vec[0] == 0:
                
                J_mat = matrizJacobianoUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
            elif kin_vec[0] == 0:
                
                J_mat = matrizJacobianoDosORG(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
            elif korg_vec[0] == 0:
                
                J_mat = matrizJacobianoDosIN(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec)
            else:
                
                J_mat = matrizJacobiano(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, F_vec, sigma_vec) # np.random.random((3*nc_t, 3*nc_t)) # 
            
            # J_mat = np.random.random((2*nc_t, 2*nc_t)) # 
            
            F_vec = -F_vec
            # print(np.min(F_vec), np.max(F_vec))
            
            dx_vec = linalg.solve(J_mat, F_vec)
            
            if kin_vec[0] == 0 and korg_vec[0] == 0:
                
                dmpinnu_vec = np.zeros(nc_t)
                dmporgnu_vec = np.zeros(nc_t)
                dx_vec = ordenTresToUno(dx_vec, dmpinnu_vec, dmporgnu_vec)
                #mnu_average = np.average(mpFnu_vec)
            elif kin_vec[0] == 0:
                
                dmpFnu_vec, dmporgnu_vec = deUnoaDos(dx_vec)
                dmpinnu_vec = np.zeros(nc_t)
                dx_vec = ordenTresToUno(dmpFnu_vec, dmpinnu_vec, dmporgnu_vec)
                #mnu_average = np.average(np.concatenate((mpFnu_vec, mporgnu_vec)))
            elif korg_vec[0] == 0:
                
                dmpFnu_vec, dmpinnu_vec = deUnoaDos(dx_vec)
                dmporgnu_vec = np.zeros(nc_t)
                dx_vec = ordenTresToUno(dmpFnu_vec, dmpinnu_vec, dmporgnu_vec)
                #mnu_average = np.average(np.concatenate((mpFnu_vec, mpinnu_vec)))
            #else:
                
                #mnu_average = np.average(mpnus_vec)
            
            for i in range(len(celdasHF_vec)):
                
                ecua_por = 2 #      FH = 0     FN = 1     in = 2     org = 3
                indeHF = celdasHF_vec[i]
                dx_vec[3*indeHF + agg(ecua_por)] = 0
                
                ecua_por = 3 #      FH = 0     FN = 1     in = 2     org = 3
                dx_vec[3*indeHF + agg(ecua_por)] = 0
                            
            auxvec = mpnus_vec + dx_vec
            
            mpFnu_vec, mpinnu_vec, mporgnu_vec = deUnoaTres(auxvec)
            
            if kin_vec[0] == 0 and korg_vec[0] == 0:
                
                F_vec = vectorResiduosUno(lista_dt, fractal, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
            elif kin_vec[0] == 0:
                
                F_vec = vectorResiduosDosORG(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
            elif korg_vec[0] == 0:
                
                F_vec = vectorResiduosDosIN(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec)
            else:
                
                F_vec = vectorResiduos(lista_dt, fractal, modelo, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJveHF_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, sigma_vec) # np.random.random(3*nc_t) # 
            
            val_anterior = val_bal
            dp_anterior = dp_norm
            
            val_bal = np.sum(F_vec) # abs() # ran.random()*1525.6329147989 # 
            
            dp_norm = np.sum(dx_vec) # linalg.norm(dx_vec)/nc_t # ran.random()*1525.6329147989 # 
            mpnus_vec = auxvec
            mpite_mat = np.append(mpite_mat, np.array([mpnus_vec.tolist()]), axis=0)
            np.savetxt(nombre_clave + '_mpite.csv', mpite_mat, delimiter=',', fmt='%f')
            
            NIT += 1
            
            """
            if (abs(dp_norm) < abs(dp_anterior) and abs(val_bal) < abs(val_anterior)) or NIT == 1:
                
                bal_best = val_bal
                dp_best = dp_norm
                mpnus_vec_best = mpnus_vec
                NIT_best = NIT
            """
            
            end = time.time()
            print(str(delta_t) + ', ' + str(NIT) + ', ' + str(val_bal) + ', ' + str(dp_norm) + ', ' + str(end - start) + ', ' + str(NIT_ciclos) + ', ' + str(funPVT(pvt_df, 'p', 0.5*(pF_vec[ind] + pF_vec[indimagen]), 'm', 'p', 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen]))) + ', ' + str(q_HF)) # 
            aux_mat = np.append(aux_mat, np.array([[delta_t, NIT, val_bal, dp_norm, end - start, cambio, funPVT(pvt_df, 'p', 0.5*(pF_vec[ind] + pF_vec[indimagen]), 'm', 'p', 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen])), q_HF]]), axis=0)
            iteracion_mat = aux_mat
            iteracion_df = pd.DataFrame()
            iteracion_df['dt'] = iteracion_mat[:, 0]
            iteracion_df['NIT'] = iteracion_mat[:, 1]
            iteracion_df['Balance de Materia'] = iteracion_mat[:, 2]
            iteracion_df['norma(dm)'] = iteracion_mat[:, 3]
            iteracion_df['Tiempo Ejecucion'] = iteracion_mat[:, 4]
            iteracion_df['cambio'] = iteracion_mat[:, 5]
            iteracion_df['presion'] = iteracion_mat[:, 6]
            iteracion_df['gasto'] = iteracion_mat[:, 7]
            iteracion_df.to_csv(nombre_clave + '_ocasion.csv')
        
        if NIT < 2: #  and NIT_ciclos < 1 #  and abs(bal_best) < 1
            
            delta_t = 2*delta_t
            NIT = 0
            mpFnu_vec = mpFn_vec
            mpinnu_vec = mpinn_vec
            mporgnu_vec = mporgn_vec
            F_vec = F_anterior
            val_bal = np.sum(F_vec)
            val_anterior = 100*val_bal
            NIT_ciclos += 1
        
        if abs(val_bal) > 1:
            
            delta_t = 0.5*delta_t
            NIT = 0
            mpFnu_vec = mpFn_vec
            mpinnu_vec = mpinn_vec
            mporgnu_vec = mporgn_vec
            F_vec = F_anterior
            val_bal = np.sum(F_vec)
            val_anterior = 100*val_bal
            NIT_ciclos += 1
    
    """
    if abs(bal_best) < abs(val_bal) or abs(dp_best) < abs(dp_norm):
        
        val_bal = bal_best
        dp_norm = dp_best
        mpnus_vec = mpnus_vec_best
        NIT = NIT_best
    """
    
    return mpnus_vec, val_bal, dp_norm, NIT, aux_mat, delta_t, mpite_mat, q_HF, J_estatus, J_ante

def calculaGasto(pvt_df, wF, rw, val_k, p0, nF, ccv, mpwf, mp_q): # Formula para calcular gasto para el caso de gasto variable
    
    Atrans = wF*2*mt.pi*rw
    dxx = mt.sqrt(2)*rw
    val_miuA = funPVT(pvt_df, 'p', p0, 'm', 'miu', mp_q)
    q = (nF*3769804211.15134*Atrans*val_k*(mp_q - mpwf))/(ccv*val_miuA*dxx)
    
    if q < 0:
        
        q = 0
    
    return q

# @jit
def desde0(tiempo_limite, nombre_clave, fractal, fractal_option, gasto_variable, modelo): # Simulador que inicia desde el tiempo cero # , sigmas_vals
    
    opc = 2 # Type of transmissibility (1 = Rosa, 2 = Camacho)
    
    # # CARGA DE TABLA EN EXCEL DE DATOS
    
    np.set_printoptions(precision=6)
    np.set_printoptions(suppress=True)
    datos = pd.read_excel('Datos_' + nombre_clave + '.xlsx')
    wF = datos['Value'][0] # Hydraulic fracture width [ft]
    ye = datos['Value'][1] # df/2 Distance between hydraulic fractures [ft]
    theta = datos['Value'][2] # Angulo inclinación pozo [grades]
    zref = datos['Value'][3] # Profundidad de pozo [ft]
    hF = datos['Value'][4] # 1/2 Hydraulic fracture height [ft]
    rw = datos['Value'][5] # Wellbore radius [ft]
    xF = datos['Value'][6] # Hydraulic fracture half - length [ft]
    Szz = datos['Value'][7] # Vertical stress [psi]
    Sxx = datos['Value'][8] # Maximum horizontal stress [psi]
    Syy = datos['Value'][9] # Minimum horizontal stress [psi]
    k_HF = datos['Value'][10] # Hydraulic fracture permeability [md]
    kx_NF = datos['Value'][11] # Natural fracture permeability x (only in homogeneous case)
    ky_NF = datos['Value'][12] # Natural fracture permeability y (only in homogeneous case)
    kz_NF = datos['Value'][13] # Natural fracture permeability z (only in homogeneous case)
    k_in = datos['Value'][14] # Matrix permeability [md]
    k_org = datos['Value'][15] # Organic permeability [md]
    fi_HF = datos['Value'][16] # Hydraulic fracture porosity [fraction]
    fi_NF = datos['Value'][17] # Natural fracture porosity (only in homogeneous case)
    fi_in = datos['Value'][18] # Matrix porosityy [fraction]
    fi_org = datos['Value'][19] # Organic porosityy [fraction]
    ct_HF = datos['Value'][20] # Hydraulic fracture total compressibility [1/psi]
    ct_NF = datos['Value'][21] # Natural fracture total compressibility [1/psi]
    ct_in = datos['Value'][22] # Matrix total compressibility [1/psi]
    ct_org = datos['Value'][23] # Organic total compressibility [1/psi]
    dfx_entry = datos['Value'][24] # Fractal dimension x []
    dfy_entry = datos['Value'][25] # Fractal dimension y []
    dfz_entry = datos['Value'][26] # Fractal dimension z []
    theta_x_entry = datos['Value'][27] # Conectivity x []
    theta_y_entry = datos['Value'][28] # Conectivity y []
    theta_z_entry = datos['Value'][29] # Conectivity z []
    Lx_entry = datos['Value'][30] # Characteristic length [ft]
    Ly_entry = datos['Value'][31] # Characteristic length [ft]
    Lz_entry = datos['Value'][32] # Characteristic length [ft]
    kxref_entry = datos['Value'][33] # Characteristic permeability x [md]
    kyref_entry = datos['Value'][34] # Characteristic permeability y [md]
    kzref_entry = datos['Value'][35] # Characteristic permeability z [md]
    kref_entry = datos['Value'][36] # Characteristic permeability [md]
    firef_entry = datos['Value'][37] # Characteristic porosity [fraction]
    sigmaref_entry = datos['Value'][38] # Characteristic form factor [1/ft2]
    dsx_entry = datos['Value'][39] # Fractal dimension x for the form factor []
    dsy_entry = datos['Value'][40] # Fractal dimension y for the form factor []
    dsz_entry = datos['Value'][41] # Fractal dimension z for the form factor []
    sigma_orgtoin = datos['Value'][42] # Organic to inorganic matrix form factor
    sigma_NF_homo = datos['Value'][43] # Sigma of the natural fracture (Only in the homogeneous case)
    p_base = datos['Value'][44] # Base pressure [psi]
    p_max = datos['Value'][45] # Maximum pressure [psi]
    no_inter = datos['Value'][46] # Number intervals []
    gamma_g = datos['Value'][47] # Gas specific gravity []
    yN2 = datos['Value'][48] # Molar fraction of N2 []
    yCO2 = datos['Value'][49] # Molar fraction of CO2 []
    yH2S = datos['Value'][50] # Molar fraction of H2S []
    T_F = datos['Value'][51] # Temperature [F]
    p0 = datos['Value'][52] # Initial pressure [psi]
    c_beta = datos['Value'][53] # Non-darcy flow constant [m**1.5]
    nF = datos['Value'][54] # Number of hydraulic fractures []
    q = datos['Value'][55] # Constant flow rate [ft3/d] # 0 # 
    alpha_NF = datos['Value'][56] # Natural fracture order of fractional derivative of time
    alpha_in = datos['Value'][57] # Inorganic matrix order of fractional derivative of time
    alpha_org = datos['Value'][58] # Organic matrix order of fractional derivative of time
    tau = datos['Value'][59] # Tortuosity
    alpr = datos['Value'][60] # Tangential momentum accommodation coefficient
    V_L = datos['Value'][61] # Langmuir volume
    p_L = datos['Value'][62] # Langmuir pressure
    pwf = datos['Value'][63] # Bottomhole flowing pressure # 3675 # 3450
    sigma_NF = datos['Value'][64] # Natural fracture form factor setting parameter
    sigma_in = datos['Value'][65] # Inorganic matrix form factor setting parameter
    sigma_org = datos['Value'][66] # Organic matrix form factor setting parameter
    a1_g = datos['Value'][67] # Characteristic parameter of rock a1
    c1_g = datos['Value'][68] # Characteristic parameter of rock c1
    fir1_g = datos['Value'][69] # Reference porosity of rock fir1
    
    fir1_g = fi_HF
    if fi_NF > 0 and fi_NF < fir1_g:
        
        fir1_g = fi_NF
    if fi_in > 0 and fi_in < fir1_g:
        
        fir1_g = fi_in
    if fi_org > 0 and fi_org < fir1_g:
        
        fir1_g = fi_org
    fir1_g = fir1_g/1000000
    
    D = 2 # Euclidean dimension
    errorF = 0.0001 # Maximum error tolerance in mass balance for iterative system convergence
    cambio = -1 # Change for Jacobian derivatives
    dti = 0.0000115740740740741 # [días] # Initial time change, 1 seg
    opc = 2 # Type of transmissibility (1 = Rosa, 2 = Camacho)
    
    
    # # CONSTRUCCION DE MALLA
    # # la orientación de los ejes esta orientado en relación con los esfuerzos en el yacimiento
    nc_x, nc_y, nc_z, xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec,  dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec = construccionMalla(wF, ye, rw, hF, theta, zref, xF)
    
    nc_xy = nc_x*nc_y
    nc_t = nc_x*nc_y*nc_z
    print(nc_x, nc_y, nc_z, nc_xy, nc_t, 3*nc_t)
    # 12 18 20 216 4320
    
    celdasHF_vec, r_mat, ii_vec, jj_vec, kk_vec, vecinosHF_mat, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, tJHF_mat, tJveHF_mat, tJmatriz_mat = vectoresAuxiliaresMalla(xF, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec)
    
    # # DISTRIBUCIÓN INICIAL DE PERMEABILIDADES Y POROSIDADES
    err = 0.04 # Error
    
    # Factor de Forma como una ley de potencias
    sigma_R = np.zeros(nc_t)
    for i in range(nc_t):
    
        sigma_R[i] = sigmaFun(dxl_vec[int(CGtoCX(nc_x, i))], dyl_vec[int(CGtoCY(nc_xy, nc_x, i))], dzl_vec[int(CGtoCZ(nc_xy, i))])
    
    if (kref_entry != 666):
        
        kref = kref_entry
    else:
        
        kref = (kx_NF + ky_NF + kz_NF)/3
    
    if (firef_entry != 666):
        
        firef = firef_entry
    else:
        
        firef = fi_NF
    
    if (sigmaref_entry != 666):
        
        sigmaref = sigmaref_entry
    else:
        
        sigmaref = sigma_R.max()
    
    aux_mat = np.zeros((nc_x, nc_z))
    for i in range(nc_x):
        for k in range(nc_z):
            
            aa = AElipse(hF, xF, xc_vec[i], zc_vec[k])
            aux_mat[i, k] = aa
    aa_min_aux = aux_mat.min()
    
    aa_min_aux = aux_mat.min()
    aux = consLeyPotencias(err, k_HF, aa_min_aux, xF)
    alp_kref = aux[1]
    A_kref = k_HF/(aa_min_aux**alp_kref)
    
    aux = consLeyPotencias(err, fi_HF, aa_min_aux, xF)
    alp_firef = aux[1]
    A_firef = fi_HF/(aa_min_aux**alp_firef)
    
    aux = consLeyPotencias(err, k_HF, aa_min_aux, xF)
    # A_k_HF = aux[0]
    alp_k_HF = aux[1]
    # k_extra = aux[2]
    # conta = aux[3]
    A_k_HF = k_HF/(aa_min_aux**alp_k_HF)
    
    aux = consLeyPotencias(err, fi_HF, aa_min_aux, xF)
    alp_fi_HF = aux[1]
    A_fi_HF = fi_HF/(aa_min_aux**alp_fi_HF)
    
    aux = consLeyPotencias(err, sigmaref, aa_min_aux, xF)
    alp_sigref = aux[1]
    A_sigref = sigmaref/(aa_min_aux**alp_sigref)
    
    fiin_vec = np.zeros(nc_t) + fi_in
    fiorg_vec = np.zeros(nc_t) + fi_org
    kin_vec = np.zeros(nc_t) + k_in
    korg_vec = np.zeros(nc_t) + k_org
    
    if fractal == 0:
        
        fiF_vec = np.zeros(nc_t) + fi_NF
        kFx_vec = np.zeros(nc_t) + kx_NF
        kFy_vec = np.zeros(nc_t) + ky_NF
        kFz_vec = np.zeros(nc_t) + kz_NF
        sigma_vec = np.zeros(nc_t) + sigma_NF_homo
        for i in range(len(celdasHF_vec)):
            
            ind = celdasHF_vec[i]
            fiF_vec[ind] = fi_HF
            kFx_vec[ind] = k_HF
            kFy_vec[ind] = k_HF
            kFz_vec[ind] = k_HF
            sigma_vec[ind] = sigmaref
    elif fractal == 1:
        
        kFx_mat, kFy_mat, kFz_mat, kFx_vec, kFy_vec, kFz_vec, fiF_mat, fiF_vec, sigma_vec = distribucion_fractal(rw, fir1_g, p0, fractal_option, nc_x, nc_y, nc_z, r_mat, xF, hF, xc_vec, yc_vec, zc_vec, kref, k_in, firef, fi_in, A_kref, alp_kref, A_firef, alp_firef, Sxx, Syy, Szz, zref, D_vec, sigmaref, sigma_R, A_sigref, alp_sigref, A_k_HF, alp_k_HF, A_fi_HF, alp_fi_HF, wF, ii_vec, jj_vec, kk_vec, D, dfx_entry, dfy_entry, dfz_entry, theta_x_entry, theta_y_entry, theta_z_entry, Lx_entry, Ly_entry, Lz_entry, kxref_entry, kyref_entry, kzref_entry, dsx_entry, dsy_entry, dsz_entry, nombre_clave)
        
        kx_aver_HF = 0
        ky_aver_HF = 0
        kz_aver_HF = 0
        fi_aver_HF = 0
        sig_aver_HF = 0
        for i in range(len(celdasHF_vec)):
            
            ind = celdasHF_vec[i]
            kx_aver_HF += kFx_vec[ind]
            ky_aver_HF += kFy_vec[ind]
            kz_aver_HF += kFz_vec[ind]
            fi_aver_HF += fiF_vec[ind]
            sig_aver_HF += sigma_vec[ind]
        kx_aver_HF = kx_aver_HF/len(celdasHF_vec)
        ky_aver_HF = ky_aver_HF/len(celdasHF_vec)
        kz_aver_HF = kz_aver_HF/len(celdasHF_vec)
        fi_aver_HF = fi_aver_HF/len(celdasHF_vec)
        sig_aver_HF = sig_aver_HF/len(celdasHF_vec)
        
        print(kx_aver_HF, ky_aver_HF, kz_aver_HF)
        
        kx_aver_NF = 0
        ky_aver_NF = 0
        kz_aver_NF = 0
        fi_aver_NF = 0
        sig_aver_NF = 0
        for i in range(len(celdasVecinasHF_vec)):
            
            ind = celdasVecinasHF_vec[i]
            kx_aver_NF += kFx_vec[ind]
            ky_aver_NF += kFy_vec[ind]
            kz_aver_NF += kFz_vec[ind]
            fi_aver_NF += fiF_vec[ind]
            sig_aver_NF += sigma_vec[ind]
        for i in range(len(celdasMatriz_vec)):
            
            ind = celdasMatriz_vec[i]
            kx_aver_NF += kFx_vec[ind]
            ky_aver_NF += kFy_vec[ind]
            kz_aver_NF += kFz_vec[ind]
            fi_aver_NF += fiF_vec[ind]
            sig_aver_NF += sigma_vec[ind]
        kx_aver_NF = kx_aver_NF/(len(celdasVecinasHF_vec) + len(celdasMatriz_vec))
        ky_aver_NF = ky_aver_NF/(len(celdasVecinasHF_vec) + len(celdasMatriz_vec))
        kz_aver_NF = kz_aver_NF/(len(celdasVecinasHF_vec) + len(celdasMatriz_vec))
        fi_aver_NF = fi_aver_NF/(len(celdasVecinasHF_vec) + len(celdasMatriz_vec))
        sig_aver_NF = sig_aver_NF/(len(celdasVecinasHF_vec) + len(celdasMatriz_vec))
        
    np.savetxt(nombre_clave + '_sig.csv', sigma_vec, delimiter=',', fmt='%f')
    
    
    # # CONSTRUCCIÓN DE PROPIEDADES PVT
    
    # # Calculo del PVT
    pvt_df = createPVT(p_base, p_max, no_inter, gamma_g, yN2, yCO2, yH2S, T_F)
    pvt_df.to_excel(nombre_clave + '_pvt.xlsx')
    
    
    # # Validación de PVT
    aux = funPVT(pvt_df, 'p', p0, 'p', 'miu', p0) # Función para interpolar tablas de PVT
    print('miu: ', aux)
    
    
    # # DISTRIBUCIÓN INICIAL DE PRESIONES Y PSEUDOPRESIONES
    
    pF_vec = p0 + np.zeros(nc_t)
    pin_vec = p0 + np.zeros(nc_t)
    porg_vec = p0 + np.zeros(nc_t)
    # # mp = pseudopresion
    m0 = funPVT(pvt_df, 'p', p0, 'p', 'm', p0)
    m_L = funPVT(pvt_df, 'p', p_L, 'p', 'm', p_L)
    mpFn_vec = m0 + np.zeros(nc_t)
    mpinn_vec = m0 + np.zeros(nc_t)
    mporgn_vec = m0 + np.zeros(nc_t)
    
    # print(p0, m0, (0.0052/5000)*m0)
    
    mpFnu_vec = mpFn_vec
    mpinnu_vec = mpinn_vec
    mporgnu_vec = mporgn_vec
    
    sumamF_vec = sumamin_vec = sumamorg_vec = np.empty((0, len(mpFn_vec)))
    sumamF_vec = np.append(sumamF_vec, np.array([mpFn_vec.tolist()]), axis=0)
    sumamin_vec = np.append(sumamin_vec, np.array([mpinn_vec.tolist()]), axis=0)
    sumamorg_vec = np.append(sumamorg_vec, np.array([mporgn_vec.tolist()]), axis=0)
    conta_t = 0
    suma_dt = 0
    lista_dt = []
    
    ccv = (595707029856*2*p0)/(funPVT(pvt_df, 'p', p0, 'p', 'miu', p0)*funPVT(pvt_df, 'p', p0, 'p', 'Z', p0)) # ccv [1/día]
    # print(p0, m0, ccv)
    
    mpwf = funPVT(pvt_df, 'p', p_L, 'p', 'm', pwf)
    
    
    delta_t = dti # ran.random()*dti
    
    dinamica_mat = np.empty((0, 12))
    dinamica_mat = np.append(dinamica_mat, np.array([[conta_t, suma_dt, 0, 0, 0, 0, 0, 0, m0, p0, m0, p0]]), axis=0)
    
    mpnus_vec = ordenTresToUno(mpFnu_vec, mpinnu_vec, mporgnu_vec)
    mpnus_mat = np.empty((0, len(mpnus_vec)))
    mpnus_mat = np.append(mpnus_mat, np.array([mpnus_vec.tolist()]), axis=0)
    
    aux_vec = np.append(fiF_vec, kFx_vec)
    aux_vec = np.append(aux_vec, kFy_vec)
    aux_vec = np.append(aux_vec, kFz_vec)
    fiks_mat = np.empty((0, len(aux_vec)))
    fiks_mat = np.append(fiks_mat, np.array([aux_vec.tolist()]), axis=0)
    
    aux_vec = np.append(kin_vec, korg_vec)
    aux_vec = np.append(aux_vec, fiin_vec)
    aux_vec = np.append(aux_vec, fiorg_vec)
    fikinorg_mat = np.empty((0, len(aux_vec)))
    fikinorg_mat = np.append(fikinorg_mat, np.array([aux_vec.tolist()]), axis=0)
    
    J_estatus = 0
    J_ante = np.zeros((2*nc_t, 2*nc_t)) # [fila, columna]
    
    cooonta = 0
    ind = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    indimagen = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1)
    are = 8*dyl_vec[0]*(dxl_vec[0] + dzl_vec[int(nc_z/2)])
    iteracion_mat = np.empty((0, 8))
    mpite_mat = np.empty((0, len(mpnus_vec)))
    while delta_t < tiempo_limite: #  # 6214
        
        # # DEFINICIÓN DE GASTOS PARA LAS CELDAS PRODUCTORAS
        if gasto_variable == 1:
            
            mp_q = 0.5*(mpFnu_vec[ind] + mpFnu_vec[indimagen])
            val_k = 0.5*(knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[ind], kFx_vec[ind], mpFnu_vec[ind], mpFn_vec[ind]) + knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[indimagen], kFx_vec[indimagen], mpFnu_vec[indimagen], mpFn_vec[indimagen]))
            q = calculaGasto(pvt_df, wF, rw, val_k, p0, nF, ccv, mpwf, mp_q)
            q = q*nF
        
        q_HF = q/(8*nF)
        
        # print(pwf, q, q_HF)
        
        mpnus_vec, val_bal, dp_norm, NIT, aux_mat, delta_t, mpite_mat, q_HF, J_estatus, J_ante = sistemaIterativo(lista_dt, J_estatus, J_ante, fractal, modelo, m0, mpwf, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, errorF, mpite_mat, nombre_clave, sigma_vec)
        
        q = 8*nF*q_HF
        
        iteracion_mat = np.append(iteracion_mat, aux_mat, axis=0)
        iteracion_df = pd.DataFrame()
        iteracion_df['dt'] = iteracion_mat[:, 0]
        iteracion_df['NIT'] = iteracion_mat[:, 1]
        iteracion_df['Balance de Materia'] = iteracion_mat[:, 2]
        iteracion_df['norma(dm)'] = iteracion_mat[:, 3]
        iteracion_df['Tiempo Ejecucion'] = iteracion_mat[:, 4]
        iteracion_df['cambio'] = iteracion_mat[:, 5]
        iteracion_df['presion'] = iteracion_mat[:, 6]
        iteracion_df['gasto'] = iteracion_mat[:, 7]
        # print(iteracion_df)
        iteracion_df.to_excel(nombre_clave + '_iteraciones.xlsx')
        
        conta_t += 1
        suma_dt += delta_t
        noRee = noRe(pvt_df, gamma_g, T_F, q, are, wF, p0, mpnus_vec[3*ind])
        if kin_vec[0] == 0 and korg_vec[0] == 0:
            
            mp_q = np.average(mpFnu_vec)
        elif kin_vec[0] == 0:
            
            mp_q = np.average(np.append(mpFnu_vec, mporgnu_vec))
        elif korg_vec[0] == 0:
            
            mp_q = np.average(np.append(mpFnu_vec, mpinnu_vec))
        else:
            
            mp_q = np.average(np.append(np.append(mpFnu_vec, mpinnu_vec), mporgnu_vec))
        dinamica_mat = np.append(dinamica_mat, np.array([[conta_t, suma_dt, q, delta_t, val_bal, dp_norm, NIT, noRee, 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen]), funPVT(pvt_df, 'p', p0, 'm', 'p', 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen])), mp_q, funPVT(pvt_df, 'p', p0, 'm', 'p', mp_q)]]), axis=0)
        dinamica_df = pd.DataFrame()
        dinamica_df['Contador Tiempo'] = dinamica_mat[:, 0]
        dinamica_df['Tiempo Total'] = dinamica_mat[:, 1]
        dinamica_df['Gasto'] = dinamica_mat[:, 2]
        dinamica_df['dt'] = dinamica_mat[:, 3]
        dinamica_df['Balance de Materia'] = dinamica_mat[:, 4]
        dinamica_df['norma(dm)'] = dinamica_mat[:, 5]
        dinamica_df['NIT'] = dinamica_mat[:, 6]
        dinamica_df['noRe'] = dinamica_mat[:, 7]
        dinamica_df['pseudopresion'] = dinamica_mat[:, 8]
        dinamica_df['presion'] = dinamica_mat[:, 9]
        dinamica_df['m_media'] = dinamica_mat[:, 10]
        dinamica_df['p_media'] = dinamica_mat[:, 11]
        # print(dinamica_df)
        dinamica_df.to_excel(nombre_clave + '_dinamica.xlsx')
        
        mpnus_mat = np.append(mpnus_mat, np.array([mpnus_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_mpnus.csv', mpnus_mat, delimiter=',', fmt='%f')
        
        mpFnu_vec, mpinnu_vec, mporgnu_vec = deUnoaTres(mpnus_vec)
        
        sumamF_vec = np.append(sumamF_vec, np.array([mpFnu_vec.tolist()]), axis=0)
        sumamin_vec = np.append(sumamin_vec, np.array([mpinnu_vec.tolist()]), axis=0)
        sumamorg_vec = np.append(sumamorg_vec, np.array([mporgnu_vec.tolist()]), axis=0)
        
        for i in range(nc_t):
            
            kFx_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFx_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kFy_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFy_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kFz_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFz_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kin_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[i], kin_vec[i], mpinnu_vec[i], mpinn_vec[i])
            korg_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[i], korg_vec[i], mporgnu_vec[i], mporgn_vec[i])
            fiF_vec[i] = finuma1(ccv, fir1_g, a1_g, fiF_vec[i], mpFnu_vec[i], mpFn_vec[i])
            fiin_vec[i] = finuma1(ccv, fir1_g, a1_g, fiin_vec[i], mpinnu_vec[i], mpinn_vec[i])
            fiorg_vec[i] = finuma1(ccv, fir1_g, a1_g, fiorg_vec[i], mporgnu_vec[i], mporgn_vec[i])
        
        aux_vec = np.append(kin_vec, korg_vec)
        aux_vec = np.append(aux_vec, fiin_vec)
        aux_vec = np.append(aux_vec, fiorg_vec)
        fikinorg_mat = np.append(fikinorg_mat, np.array([aux_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_fikinorg.csv', fikinorg_mat, delimiter=',', fmt='%0.16f')
        
        aux_vec = np.append(fiF_vec, kFx_vec)
        aux_vec = np.append(aux_vec, kFy_vec)
        aux_vec = np.append(aux_vec, kFz_vec)
        fiks_mat = np.append(fiks_mat, np.array([aux_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_fiks.csv', fiks_mat, delimiter=',', fmt='%0.16f')
        
        mpFn_vec = mpFnu_vec
        mpinn_vec = mpinnu_vec
        mporgn_vec = mporgnu_vec
        lista_dt.append(delta_t)
        
        delta_t = 2*delta_t
        
        cooonta += 1
    
    return 'miau'

# @jit
def retomado(tiempo_limite, nombre_clave, fractal, fractal_option, gasto_variable, modelo): # Simulación que inicia apartir de cualquier tiempo
    
    opc = 2 # Type of transmissibility (1 = Rosa, 2 = Camacho)
    
    ##### Código de fractal_option
        # fractal_option[0] cero = 0 # Opción de Calculo de Distribución
        #     1 - Esfuerzos
        #     2 - Curvas de nivel
        #     3 - Ambos
        # fractal_option[1] uno = 1 # Con formula
        #     1 - Si
        #     0 - No
        # fractal_option[2] dos = 2 # Tipo formula
        #     1 - Suma
        #     2 - Producto
        # fractal_option[3] tres = 3 # Tipo de identificación
        #     1 - Simple
        #     2 - Newthon-Raphson
        # fractal_option[4] cuatro = 4 # Aplicar formula
        #     1 - Si
        #     2 - No
    
    # # CARGA DE TABLA EN EXCEL DE DATOS
    
    np.set_printoptions(precision=6)
    np.set_printoptions(suppress=True)
    datos = pd.read_excel('Datos_' + nombre_clave + '.xlsx')
    wF = datos['Value'][0] # Hydraulic fracture width [ft]
    ye = datos['Value'][1] # df/2 Distance between hydraulic fractures [ft]
    theta = datos['Value'][2] # Angulo inclinación pozo [grades]
    zref = datos['Value'][3] # Profundidad de pozo [ft]
    hF = datos['Value'][4] # 1/2 Hydraulic fracture height [ft]
    rw = datos['Value'][5] # Wellbore radius [ft]
    xF = datos['Value'][6] # Hydraulic fracture half - length [ft]
    Szz = datos['Value'][7] # Vertical stress [psi]
    Sxx = datos['Value'][8] # Maximum horizontal stress [psi]
    ct_HF = datos['Value'][20] # Hydraulic fracture total compressibility [1/psi]
    ct_NF = datos['Value'][21] # Natural fracture total compressibility [1/psi]
    ct_in = datos['Value'][22] # Matrix total compressibility [1/psi]
    ct_org = datos['Value'][23] # Organic total compressibility [1/psi]
    dfx_entry = datos['Value'][24] # Fractal dimension x []
    dfy_entry = datos['Value'][25] # Fractal dimension y []
    dfz_entry = datos['Value'][26] # Fractal dimension z []
    theta_x_entry = datos['Value'][27] # Conectivity x []
    theta_y_entry = datos['Value'][28] # Conectivity y []
    theta_z_entry = datos['Value'][29] # Conectivity z []
    Lx_entry = datos['Value'][30] # Characteristic length [ft]
    Ly_entry = datos['Value'][31] # Characteristic length [ft]
    Lz_entry = datos['Value'][32] # Characteristic length [ft]
    kxref_entry = datos['Value'][33] # Characteristic permeability x [md]
    kyref_entry = datos['Value'][34] # Characteristic permeability y [md]
    kzref_entry = datos['Value'][35] # Characteristic permeability z [md]
    kref = datos['Value'][36] # Characteristic permeability [md]
    firef = datos['Value'][37] # Characteristic porosity [fraction]
    sigmaref = datos['Value'][38] # Characteristic form factor [1/ft2]
    dsx_entry = datos['Value'][39] # Fractal dimension x for the form factor []
    dsy_entry = datos['Value'][40] # Fractal dimension y for the form factor []
    dsz_entry = datos['Value'][41] # Fractal dimension z for the form factor []
    sigma_orgtoin = datos['Value'][42] # Organic to inorganic matrix form factor
    gamma_g = datos['Value'][47] # Gas specific gravity []
    T_F = datos['Value'][51] # Temperature [F]
    p0 = datos['Value'][52] # Initial pressure [psi]
    c_beta = datos['Value'][53] # Non-darcy flow constant [m**1.5]
    nF = datos['Value'][54] # Number of hydraulic fractures []
    q = datos['Value'][55] # Constant flow rate [ft3/d] # 0 # 
    alpha_NF = datos['Value'][56] # Natural fracture order of fractional derivative of time
    alpha_in = datos['Value'][57] # Inorganic matrix order of fractional derivative of time
    alpha_org = datos['Value'][58] # Organic matrix order of fractional derivative of time
    tau = datos['Value'][59] # Tortuosity
    alpr = datos['Value'][60] # Tangential momentum accommodation coefficient
    V_L = datos['Value'][61] # Langmuir volume
    p_L = datos['Value'][62] # Langmuir pressure
    pwf = datos['Value'][63] # Bottomhole flowing pressure
    sigma_NF = datos['Value'][64] # Natural fracture form factor setting parameter
    sigma_in = datos['Value'][65] # Inorganic matrix form factor setting parameter
    sigma_org = datos['Value'][66] # Organic matrix form factor setting parameter
    a1_g = datos['Value'][67] # Characteristic parameter of rock a1
    c1_g = datos['Value'][68] # Characteristic parameter of rock c1
    fir1_g = datos['Value'][69] # Reference porosity of rock fir1
    
    D = 2 # Euclidean dimension
    errorF = 0.0001 # Maximum error tolerance in mass balance for iterative system convergence
    cambio = -1 # Change for Jacobian derivatives
    
    
    # # CONSTRUCCION DE MALLA
    
    # # la orientación de los ejes esta orientado en relación con los esfuerzos en el yacimiento
    nc_x, nc_y, nc_z, xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec,  dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec = construccionMalla(wF, ye, rw, hF, theta, zref, xF)
    
    # nc_x = 6
    # nc_y = 5
    # nc_z = 8
    # xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec = mallaNoCeldasDado(wF, ye, rw, hF, theta, zref, xF, nc_x, nc_y, nc_z)
    
    nc_xy = nc_x*nc_y
    nc_t = nc_x*nc_y*nc_z
    print(nc_x, nc_y, nc_z, nc_t, 3*nc_t)
    
    celdasHF_vec, r_mat, ii_vec, jj_vec, kk_vec, vecinosHF_mat, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, tJHF_mat, tJveHF_mat, tJmatriz_mat = vectoresAuxiliaresMalla(xF, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec)
    
    
    dinamica_df = pd.read_excel(nombre_clave + '_dinamica.xlsx')
    lin_ini_din = dinamica_df['Unnamed: 0'].count() - 1
    del dinamica_df['Unnamed: 0']
    dinamica_mat = dinamica_df.to_numpy()
    
    
    # # DISTRIBUCIÓN INICIAL DE PERMEABILIDADES Y POROSIDADES
    
    fikinorg_mat = np.genfromtxt(nombre_clave + '_fikinorg.csv', delimiter=',')
    fikinorg_mat = fikinorg_mat[0:(lin_ini_din + 1), :]
    aux_vec = fikinorg_mat[fikinorg_mat.shape[0] - 1, :]
    kin_vec = aux_vec[0:(1*nc_t)]
    korg_vec = aux_vec[(1*nc_t):(2*nc_t)]
    fiin_vec = aux_vec[(2*nc_t):(3*nc_t)]
    fiorg_vec = aux_vec[(3*nc_t):(4*nc_t)]
    
    fiks_mat = np.genfromtxt(nombre_clave + '_fiks.csv', delimiter=',')
    fiks_mat = fiks_mat[0:(lin_ini_din + 1), :]
    # print(fiks_mat.shape)
    aux_vec = fiks_mat[fiks_mat.shape[0] - 1, :]
    fiF_vec = aux_vec[0:(1*nc_t)]
    kFx_vec = aux_vec[(1*nc_t):(2*nc_t)]
    kFy_vec = aux_vec[(2*nc_t):(3*nc_t)]
    kFz_vec = aux_vec[(3*nc_t):(4*nc_t)]
    # print(len(fiF_vec), len(kFx_vec), len(kFy_vec), len(kFz_vec), len(aux_vec))
    
    sigma_vec = np.genfromtxt(nombre_clave + '_sig.csv', delimiter=',')
    
    # # Identificación de dfx, dfy, dfz, theta_x, theta_y, theta_z
    fiF_mat = vectorToArray3D(nc_x, nc_y, nc_z, fiF_vec)
    kFx_mat = vectorToArray3D(nc_x, nc_y, nc_z, kFx_vec)
    kFy_mat = vectorToArray3D(nc_x, nc_y, nc_z, kFy_vec)
    kFz_mat = vectorToArray3D(nc_x, nc_y, nc_z, kFz_vec)
    
    distribucion_fractal_valores(Sxx, Szz, p0, wF, firef, sigmaref, fractal_option, ii_vec, jj_vec, kk_vec, xc_vec, yc_vec, zc_vec, kFx_mat, kFy_mat, kFz_mat, fiF_mat, D, nc_x, nc_y, nc_z, sigma_vec, fiF_vec, r_mat, xF, kref, dfx_entry, dfy_entry, dfz_entry, theta_x_entry, theta_y_entry, theta_z_entry, Lx_entry, Ly_entry, Lz_entry, kxref_entry, kyref_entry, kzref_entry, dsx_entry, dsy_entry, dsz_entry, fractal, celdasVecinasHF_vec)
    
    
    # # CONSTRUCCIÓN DE PROPIEDADES PVT
    
    # # Calculo del PVT
    pvt_df = pd.read_excel(nombre_clave + '_pvt.xlsx')
    del pvt_df['Unnamed: 0']
    
    
    # # DISTRIBUCIÓN INICIAL DE PRESIONES Y PSEUDOPRESIONES
    
    m0 = funPVT(pvt_df, 'p', p0, 'p', 'm', p0)
    m_L = funPVT(pvt_df, 'p', p_L, 'p', 'm', p_L)
    
    ccv = (595707029856*2*p0)/(funPVT(pvt_df, 'p', p0, 'p', 'miu', p0)*funPVT(pvt_df, 'p', p0, 'p', 'Z', p0)) # ccv [1/día]
    
    mpnus_mat = np.genfromtxt(nombre_clave + '_mpnus.csv', delimiter=',')
    mpnus_mat = mpnus_mat[0:(lin_ini_din + 1), :]
    mpnus_vec = mpnus_mat[mpnus_mat.shape[0] - 1, :]
    
    mpFnu_vec, mpinnu_vec, mporgnu_vec = deUnoaTres(mpnus_vec)
    
    mpFn_vec = mpFnu_vec
    mpinn_vec = mpinnu_vec
    mporgn_vec = mporgnu_vec
    
    ps_vec = np.zeros(len(mpnus_vec))
    for i in range(len(ps_vec)):
        
        ps_vec[i] = funPVT(pvt_df, 'p', p0, 'm', 'p', mpnus_vec[i])
    
    pF_vec, pin_vec, porg_vec = deUnoaTres(ps_vec)
    
    
    sumamF_vec = sumamin_vec = sumamorg_vec = np.empty((0, len(mpFn_vec)))
    sumamF_vec = np.append(sumamF_vec, np.array([mpFn_vec.tolist()]), axis=0)
    sumamin_vec = np.append(sumamin_vec, np.array([mpinn_vec.tolist()]), axis=0)
    sumamorg_vec = np.append(sumamorg_vec, np.array([mporgn_vec.tolist()]), axis=0)
    conta_t = 0
    suma_dt = 0
    lista_dt = []
    
    
    mpwf = funPVT(pvt_df, 'p', p_L, 'p', 'm', pwf)
    
    
    # # SIMULACION
    
    # Archivos Dinámicos: fiks.csv, langmuir.csv, mpnus.csv, sumamps.csv, dinamica.xlsx
    
    conta_t = dinamica_df['Contador Tiempo'][lin_ini_din]
    suma_dt = dinamica_df['Tiempo Total'][lin_ini_din]
    if dinamica_df['dt'][lin_ini_din]/dinamica_df['Tiempo Total'][lin_ini_din] < 0.4:
        
        tipo_de_paso = 1 # Si = 0, paso logaritmico, si = 1 regular
        aumento = 72.037 - 5613*dinamica_df['dt'][lin_ini_din]
        if aumento < 1:
            
            aumento = 1 + ran.random() - ran.random()
        delta_t = aumento*dinamica_df['dt'][lin_ini_din]
    else:
        
        tipo_de_paso = 0 # Si = 0, paso logaritmico, si = 1 regular
        delta_t = (1.5 + ran.random())*dinamica_df['dt'][lin_ini_din]
    
    iteracion_df = pd.read_excel(nombre_clave + '_iteraciones.xlsx')
    del iteracion_df['Unnamed: 0']
    iteracion_mat = iteracion_df.to_numpy()
    
    mpite_mat = np.genfromtxt(nombre_clave + '_mpite.csv', delimiter=',')
    
    J_estatus = 0
    J_ante = np.zeros((2*nc_t, 2*nc_t)) # [fila, columna]
    
    cooonta = 0
    ind = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    indimagen = CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1)
    are = 8*dyl_vec[0]*(dxl_vec[0] + dzl_vec[int(nc_z/2)])
    while delta_t < tiempo_limite: #  # 6214
        
        dt_anterior = delta_t
        
        # # DEFINICIÓN DE GASTOS PARA LAS CELDAS PRODUCTORAS
        if gasto_variable == 1:
            
            mp_q = 0.5*(mpFnu_vec[ind] + mpFnu_vec[indimagen])
            val_k = 0.5*(knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[ind], kFx_vec[ind], mpFnu_vec[ind], mpFn_vec[ind]) + knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[indimagen], kFx_vec[indimagen], mpFnu_vec[indimagen], mpFn_vec[indimagen]))
            q = calculaGasto(pvt_df, wF, rw, val_k, p0, nF, ccv, mpwf, mp_q)
            q = q*nF
        
        q_HF = q/(8*nF)
        
        mpnus_vec, val_bal, dp_norm, NIT, aux_mat, delta_t, mpite_mat, q_HF, J_estatus, J_ante = sistemaIterativo(lista_dt, J_estatus, J_ante, fractal, modelo, m0, mpwf, c1_g, fir1_g, a1_g, pvt_df, vecinosHF_mat, tJHF_mat, tJveHF_mat, tJmatriz_mat, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dyc_vec, dzc_vec, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, ct_HF, ct_NF, ct_in, ct_org, gamma_g, T_F, c_beta, sigma_NF, sigma_in, sigma_org, sigma_orgtoin, alpha_NF, alpha_in, alpha_org, tau, alpr, V_L, p_L, opc, nc_x, nc_y, nc_z, m_L, conta_t, suma_dt, ccv, q_HF, fiF_vec, fiin_vec, fiorg_vec, kFx_vec, kFy_vec, kFz_vec, kin_vec, korg_vec, pF_vec, pin_vec, porg_vec, mpFn_vec, mpinn_vec, mporgn_vec, mpFnu_vec, mpinnu_vec, mporgnu_vec, sumamF_vec, sumamin_vec, sumamorg_vec, delta_t, cambio, errorF, mpite_mat, nombre_clave, sigma_vec)
        
        q = 8*nF*q_HF
        
        iteracion_mat = np.append(iteracion_mat, aux_mat, axis=0)
        iteracion_df = pd.DataFrame()
        iteracion_df['dt'] = iteracion_mat[:, 0]
        iteracion_df['NIT'] = iteracion_mat[:, 1]
        iteracion_df['Balance de Materia'] = iteracion_mat[:, 2]
        iteracion_df['norma(dm)'] = iteracion_mat[:, 3]
        iteracion_df['Tiempo Ejecucion'] = iteracion_mat[:, 4]
        iteracion_df['cambio'] = iteracion_mat[:, 5]
        iteracion_df['presion'] = iteracion_mat[:, 6]
        iteracion_df['gasto'] = iteracion_mat[:, 7]
        # print(iteracion_df)
        iteracion_df.to_excel(nombre_clave + '_iteraciones.xlsx')
        
        conta_t += 1
        suma_dt += delta_t
        noRee = noRe(pvt_df, gamma_g, T_F, q, are, wF, p0, mpnus_vec[3*ind])
        if kin_vec[0] == 0 and korg_vec[0] == 0:
            
            mp_q = np.average(mpFnu_vec)
        elif kin_vec[0] == 0:
            
            mp_q = np.average(np.append(mpFnu_vec, mporgnu_vec))
        elif korg_vec[0] == 0:
            
            mp_q = np.average(np.append(mpFnu_vec, mpinnu_vec))
        else:
            
            mp_q = np.average(np.append(np.append(mpFnu_vec, mpinnu_vec), mporgnu_vec))
        dinamica_mat = np.append(dinamica_mat, np.array([[conta_t, suma_dt, q, delta_t, val_bal, dp_norm, NIT, noRee, 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen]), funPVT(pvt_df, 'p', p0, 'm', 'p', 0.5*(mpnus_vec[3*ind] + mpnus_vec[3*indimagen])), mp_q, funPVT(pvt_df, 'p', p0, 'm', 'p', mp_q)]]), axis=0)
        dinamica_df = pd.DataFrame()
        dinamica_df['Contador Tiempo'] = dinamica_mat[:, 0]
        dinamica_df['Tiempo Total'] = dinamica_mat[:, 1]
        dinamica_df['Gasto'] = dinamica_mat[:, 2]
        dinamica_df['dt'] = dinamica_mat[:, 3]
        dinamica_df['Balance de Materia'] = dinamica_mat[:, 4]
        dinamica_df['norma(dm)'] = dinamica_mat[:, 5]
        dinamica_df['NIT'] = dinamica_mat[:, 6]
        dinamica_df['noRe'] = dinamica_mat[:, 7]
        dinamica_df['pseudopresion'] = dinamica_mat[:, 8]
        dinamica_df['presion'] = dinamica_mat[:, 9]
        dinamica_df['m_media'] = dinamica_mat[:, 10]
        dinamica_df['p_media'] = dinamica_mat[:, 11]
        # print(dinamica_df)
        dinamica_df.to_excel(nombre_clave + '_dinamica.xlsx')
        
        mpnus_mat = np.append(mpnus_mat, np.array([mpnus_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_mpnus.csv', mpnus_mat, delimiter=',', fmt='%f')
        
        mpFnu_vec, mpinnu_vec, mporgnu_vec = deUnoaTres(mpnus_vec)
        
        sumamF_vec = np.append(sumamF_vec, np.array([mpFnu_vec.tolist()]), axis=0)
        sumamin_vec = np.append(sumamin_vec, np.array([mpinnu_vec.tolist()]), axis=0)
        sumamorg_vec = np.append(sumamorg_vec, np.array([mporgnu_vec.tolist()]), axis=0)
        
        for i in range(nc_t):
            
            kFx_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFx_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kFy_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFy_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kFz_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiF_vec[i], kFz_vec[i], mpFnu_vec[i], mpFn_vec[i])
            kin_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiin_vec[i], kin_vec[i], mpinnu_vec[i], mpinn_vec[i])
            korg_vec[i] = knuma1(ccv, c1_g, fir1_g, a1_g, fiorg_vec[i], korg_vec[i], mporgnu_vec[i], mporgn_vec[i])
            fiF_vec[i] = finuma1(ccv, fir1_g, a1_g, fiF_vec[i], mpFnu_vec[i], mpFn_vec[i])
            fiin_vec[i] = finuma1(ccv, fir1_g, a1_g, fiin_vec[i], mpinnu_vec[i], mpinn_vec[i])
            fiorg_vec[i] = finuma1(ccv, fir1_g, a1_g, fiorg_vec[i], mporgnu_vec[i], mporgn_vec[i])
        
        aux_vec = np.append(kin_vec, korg_vec)
        aux_vec = np.append(aux_vec, fiin_vec)
        aux_vec = np.append(aux_vec, fiorg_vec)
        fikinorg_mat = np.append(fikinorg_mat, np.array([aux_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_fikinorg.csv', fikinorg_mat, delimiter=',', fmt='%0.16f')
        
        aux_vec = np.append(fiF_vec, kFx_vec)
        aux_vec = np.append(aux_vec, kFy_vec)
        aux_vec = np.append(aux_vec, kFz_vec)
        fiks_mat = np.append(fiks_mat, np.array([aux_vec.tolist()]), axis=0)
        np.savetxt(nombre_clave + '_fiks.csv', fiks_mat, delimiter=',', fmt='%0.16f')
        
        # ps_vec = ordenTresToUno(pF_vec, pin_vec, porg_vec)
        # for i in range(len(ps_vec)):
            
        #     ps_vec[i] = funPVT(pvt_df, 'p', ps_vec[i], 'm', 'p', mpnus_vec[i])
        
        # pF_vec, pin_vec, porg_vec = deUnoaTres(ps_vec)
        
        mpFn_vec = mpFnu_vec
        mpinn_vec = mpinnu_vec
        mporgn_vec = mporgnu_vec
        lista_dt.append(delta_t)
        
        if tipo_de_paso == 0:
            
            if delta_t >= dt_anterior:
                
                delta_t = (1.5 + ran.random())*delta_t
            else:
                
                delta_t = 0.31*(dt_anterior + delta_t)
                tipo_de_paso = 1
        elif tipo_de_paso == 1:
            
            sino = ran.random()
            if sino < 0.5:
                
                delta_t = (1/ran.random())*delta_t
            else:
                
                if delta_t > dt_anterior:
                    
                    delta_t = (1.5 + ran.random())*delta_t
                    tipo_de_paso == 0
                elif delta_t < dt_anterior:
                    
                    delta_t = 0.31*(dt_anterior + delta_t)
                else:
                    
                    aumento = 72.037 - 5613*delta_t
                    if aumento < 1:
                        
                        aumento = 1 + ran.random() - ran.random()
                    delta_t = aumento*delta_t
        
        if mpnus_vec.min() < 0:
            
            delta_t = tiempo_limite
            print('un valor bajo demasiado')
        
        cooonta += 1
    
    return 'miau'

# @jit
def vectorToArray3D(nc_x, nc_y, nc_z, aux_vec): # Transforma de un vector a un array tridimensional
    
    nc_t = nc_x*nc_y*nc_z
    nc_xy = nc_x*nc_y
    
    aux_mat = np.zeros((nc_x, nc_y, nc_z))
    for i in range(nc_t):
        
        aux_mat[CGtoCX(nc_x, i), CGtoCY(nc_xy, nc_x, i), CGtoCZ(nc_xy, i)] = aux_vec[i]
    
    return aux_mat

























