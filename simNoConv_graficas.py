# - * - coding: utf - 8 - * - 
"""
Created on Thu Jan 16 14:19:55 2020

@author: rosam
"""



import bibNoConvGraficas as ncg

import pandas as pd
import numpy as np
# import math as mt
# import random as ran
# import matplotlib.pyplot as plt


nF = 1
nombre_clave = 'barnett_cipolla2010_1_1_10p'

# Y curvas dinámica.xlsx
# Carpetas: 5_planos, 3_masimagenes, 4_gifs
dinamicaplots = 0 # 1 = sí, 0 = no

# Interruptor de grafica de pseudopresión en celda productora y al azar
# Carpetas: 3_masimagenes
pseudoOnOff = 0 # 1 = sí, 0 = no

# Interruptor de gifs dinamicos de planos de pseudopresion# planos # 
pseudogif = 1

# Interruptor gifts de permeabilidades y porosidades
switch = 1

# Graficas de pvt
pvt = 0


tiempo_comparacion = 34*365 # 0 # 
nombre_list = ['barnett_cipolla2010_0_1_0_1000', 'barnett_cipolla2010_0_1_0_2000', 'barnett_cipolla2010_0_1_0_3000']
compa = 0



# # CARGA DE TABLA EN EXCEL DE DATOS

np.set_printoptions(precision=6)
np.set_printoptions(suppress=True)

datos = pd.read_excel('Datos_' + nombre_clave + '.xlsx')
# print(datos)
wF = datos['Value'][0] # Hydraulic fracture width [ft]
ye = datos['Value'][1] # df/2 Distance between hydraulic fractures [ft]
theta = datos['Value'][2] # Angulo inclinación pozo [grades]
zref = datos['Value'][3] # Profundidad de pozo [ft]
hF = datos['Value'][4] # 1/2 Hydraulic fracture height [ft]
rw = datos['Value'][5] # Wellbore radius [ft]
xF = datos['Value'][6] # Hydraulic fracture half - length [ft]
nF = datos['Value'][54] # Number of hydraulic fractures []


# # CONSTRUCCION DE MALLA
# # la orientación de los ejes esta orientado en relación con los esfuerzos en el yacimiento
nc_x, nc_y, nc_z, xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec,  dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec = ncg.construccionMalla(wF, ye, rw, hF, theta, zref, xF)

# nc_x = 6
# nc_y = 5
# nc_z = 8
# xl_vec, yl_vec, zl_vec, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec, dxc_vec, dxc_vec, dyc_vec, dzc_vec, D_vec, dD_vec = ncg.mallaNoCeldasDado(wF, ye, rw, hF, theta, zref, xF, nc_x, nc_y, nc_z)

nc_xy = nc_x*nc_y
nc_t = nc_x*nc_y*nc_z
print(nc_x, nc_y, nc_z, nc_xy, nc_t)

celdasHF_vec, r_mat, ii_vec, jj_vec, kk_vec, vecinosHF_mat, celdasVecinasHF_vec, celdasMatriz_vec, Axy_vec, Axz_vec, Ayz_vec, V_vec, tJHF_mat, tJveHF_mat, tJmatriz_mat = ncg.vectoresAuxiliaresMalla(xF, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, dxl_vec, dyl_vec, dzl_vec)


# # SIMULACION
# print('dt [días], NIT, Balance de Materia [ft3/día], dp_norm, Tiempo Ejecución [seg], cambio')

dinamica_df = pd.read_excel(nombre_clave + '_dinamica.xlsx')
ntiempos = dinamica_df['Unnamed: 0'].count()
del dinamica_df['Unnamed: 0']

tiempo = dinamica_df['Tiempo Total']

ind = int(np.random.rand()*(ntiempos - 1)) + 1

dt = round(tiempo[ind], 6)


if dinamicaplots != 0:
    
    ncg.dinamicaPlots(dinamica_df, nombre_clave, nF)


# DISTRIBUCIÓN DE PERMEABILIDADES Y POROSIDADES
if switch != 0:
    
    fiks_mat = np.genfromtxt(nombre_clave + '_fiks.csv', delimiter=',')
    fiF_mat = fiks_mat[:, 0:(1*nc_t)]
    kFx_mat = fiks_mat[:, (1*nc_t):(2*nc_t)]
    kFy_mat = fiks_mat[:, (2*nc_t):(3*nc_t)]
    kFz_mat = fiks_mat[:, (3*nc_t):(4*nc_t)]
    
    aux_vec = fiks_mat[ind, :] # + np.arange(0, 4*nc_t, 1)
    fiF_vec = aux_vec[0:(1*nc_t)]
    kFx_vec = aux_vec[(1*nc_t):(2*nc_t)]
    kFy_vec = aux_vec[(2*nc_t):(3*nc_t)]
    kFz_vec = aux_vec[(3*nc_t):(4*nc_t)]
    
    aux_vec = fiF_vec
    aux_mat = ncg.vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
    clave_grafica = 'fi_FN'
    unidades = ' [frac]'
    val_min = fiks_mat[:, 0:(1*nc_t)].min()
    val_max = fiks_mat[:, 0:(1*nc_t)].max()
    
    dina_mat = fiF_mat
    val_max = dina_mat.max()
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 3)
    
    # ncg.planoEnCurvas(dt, ind, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, aux_mat, clave_grafica, unidades, nombre_clave)
    
    # ncg.planos3D(dt, ind, xc_vec, yc_vec, zc_vec, nc_z, clave_grafica, unidades, aux_mat, val_max, val_min, nombre_clave)
    
    aux_vec = kFx_vec
    aux_mat = ncg.vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
    clave_grafica = 'kx_FN'
    unidades = ' [mD]'
    
    # ncg.planoEnCurvas(dt, ind, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, aux_mat, clave_grafica, unidades, nombre_clave)
    
    # ncg.planos3D(dt, ind, xc_vec, yc_vec, zc_vec, nc_z, clave_grafica, unidades, aux_mat, val_max, val_min, nombre_clave)
    
    # ncg.plotLogk_fi(fiF_vec, kFx_vec, kFy_vec, kFz_vec, dt, nombre_clave, ind)
    
    dina_mat = kFx_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 2)
    
    clave_grafica = 'ky_FN'
    dina_mat = kFy_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 2)
    
    clave_grafica = 'kz_FN'
    dina_mat = kFz_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 2)
    
    fikinorg_mat = np.genfromtxt(nombre_clave + '_fikinorg.csv', delimiter=',')
    kin_mat = fikinorg_mat[:, 0:(1*nc_t)]
    korg_mat = fikinorg_mat[:, (1*nc_t):(2*nc_t)]
    fiin_mat = fikinorg_mat[:, (2*nc_t):(3*nc_t)]
    fiorg_mat = fikinorg_mat[:, (3*nc_t):(4*nc_t)]
    
    clave_grafica = 'k_in'
    dina_mat = kin_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 2)
    
    # clave_grafica = 'k_org'
    # dina_mat = korg_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    # ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 2)
    
    clave_grafica = 'fi_in'
    unidades = ' [frac]'
    dina_mat = fiin_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 3)
    
    # clave_grafica = 'fi_org'
    # dina_mat = fiorg_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    # ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 3)


# # CONSTRUCCIÓN DE PROPIEDADES PVT
# Calculo del PVT
if pvt != 0:
    
    pvt_df = pd.read_excel(nombre_clave + '_pvt.xlsx') # 
    # print(pvt_df['Unnamed: 0'].count())
    del pvt_df['Unnamed: 0']
    ncg.graficasPVT(pvt_df, nombre_clave) # Gráficas de las curvas pvt


# # DISTRIBUCIÓN PRESIONES Y PSEUDOPRESIONES
if pseudoOnOff != 0:
    
    mpnus_mat = np.genfromtxt(nombre_clave + '_mpnus.csv', delimiter=',')
    
    # Obtener datos de casos particulares
    mpFnu_mat = np.empty((0, nc_t))
    mpinnu_mat = np.empty((0, nc_t))
    mporgnu_mat = np.empty((0, nc_t))
    for i in range(mpnus_mat.shape[0]):
        
        mpnus_vec = mpnus_mat[i, :]
        mpFnu_vec, mpinnu_vec, mporgnu_vec = ncg.deUnoaTres(mpnus_vec)
        mpFnu_mat = np.append(mpFnu_mat, np.array([mpFnu_vec.tolist()]), axis=0)
        mpinnu_mat = np.append(mpinnu_mat, np.array([mpinnu_vec.tolist()]), axis=0)
        mporgnu_mat = np.append(mporgnu_mat, np.array([mporgnu_vec.tolist()]), axis=0)
    # np.savetxt('rosa_' + nombre_clave + '.csv', mporgnu_mat, delimiter=',', fmt='%f')
    # print(mpFnu_mat.min(), mpinnu_mat.min(), mporgnu_mat.min())
    
    mpnus_vec = mpnus_mat[ind, :] # 
    
    mpFnu_vec, mpinnu_vec, mporgnu_vec = ncg.deUnoaTres(mpnus_vec)
    
    aux_vec = mpFnu_vec
    aux_mat = ncg.vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
    
    clave_grafica = 'pseudopresion'
    unidades = ' [psi2/cp]'
    val_min = mpnus_mat.min()
    val_max = mpnus_mat.max()
    
    # if switch != 0:
        
    #     ncg.planoEnCurvas(dt, ind, nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, aux_mat, clave_grafica, unidades, nombre_clave)
        
    #     ncg.planos3D(dt, ind, xc_vec, yc_vec, zc_vec, nc_z, clave_grafica, unidades, aux_mat, val_max, val_min, nombre_clave)
    
    ncg.pseudoCeldaPlot(nc_x, nc_y, nc_z, mpnus_mat, tiempo, nombre_clave, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec)


if pseudogif != 0:
    
    mpnus_mat = np.genfromtxt(nombre_clave + '_mpnus.csv', delimiter=',')
    
    # Obtener datos de casos particulares
    mpFnu_mat = np.empty((0, nc_t))
    mpinnu_mat = np.empty((0, nc_t))
    mporgnu_mat = np.empty((0, nc_t))
    for i in range(mpnus_mat.shape[0]):
        
        mpnus_vec = mpnus_mat[i, :]
        mpFnu_vec, mpinnu_vec, mporgnu_vec = ncg.deUnoaTres(mpnus_vec)
        mpFnu_mat = np.append(mpFnu_mat, np.array([mpFnu_vec.tolist()]), axis=0)
        mpinnu_mat = np.append(mpinnu_mat, np.array([mpinnu_vec.tolist()]), axis=0)
        mporgnu_mat = np.append(mporgnu_mat, np.array([mporgnu_vec.tolist()]), axis=0)
    
    clave_grafica = 'pseudopresion_NF'
    unidades = ' [psi2/cp]'
    val_min = mpnus_mat.min()
    val_max = mpnus_mat.max()
    
    #-------------------------------------------------------------------------
    
    # aux_vec = np.zeros(nc_t)
    # for i in range(nc_t):
        
    #     aux_vec[i] = mt.log10(abs(zc_vec[ncg.CGtoCZ(nc_xy, i)]))
    
    # aux_mat = ncg.vectorToArray3D(nc_x, nc_y, nc_z, aux_vec)
    
    # np.savetxt('HF.csv', aux_mat[:, 0, int(nc_z/2):len(zc_vec)], delimiter=',', fmt='%f') # 
    
    # np.savetxt('xy.csv', aux_mat[:, 1:len(yc_vec), int(nc_z/2)], delimiter=',', fmt='%f')
    
    # np.savetxt('xz.csv', aux_mat[:, 1, int(nc_z/2):len(zc_vec)], delimiter=',', fmt='%f')
    
    # np.savetxt('yz.csv', aux_mat[0, 1:len(yc_vec), int(nc_z/2):len(zc_vec)], delimiter=',', fmt='%f')
    
    #-------------------------------------------------------------------------
    
    # # ind = ncg.CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2))
    # # indimagen = ncg.CXYZtoCG(nc_xy, nc_x, 0, 0, int(nc_z/2) - 1)
    # # print(ind, indimagen)
    
    # porosidad = 1
    # ind_vec = np.array([2280, 2508, 2832, 3060, 3276, 3288, 3300, 3516, 3744]) # 
    
    # fig = plt.figure()
    # plt.grid(True,which="both",ls="--",c='gray')
    
    # for i in range(len(ind_vec)):
        
    #     pseudopresion = mpnus_mat[:, 3*ind_vec[i] + ncg.agg(porosidad)]
    #     plt.semilogx(tiempo[1:], pseudopresion[1:len(tiempo)], linewidth = 0.75, label = str(ind_vec[i]))
    
    # plt.legend()
    # plt.xlabel('log10(tiempo) [día]')
    # plt.ylabel('pseudopresion [psi2/cp]')
    # fig.savefig(nombre_clave + '_pseudopresion.png', dpi=1000)
    
    #-------------------------------------------------------------------------
    
    dina_mat = mpFnu_mat # aqui
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 1)
    
    clave_grafica = 'pseudopresion_in'
    dina_mat = mpinnu_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 1)
    
    # clave_grafica = 'pseudopresion_org'
    # dina_mat = mporgnu_mat
    # ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
    # ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max, 1)


#Comparación
if compa != 0:
    
    ncg.comparativaCelda(nc_x, nc_y, nc_z, celdasHF_vec, celdasVecinasHF_vec, celdasMatriz_vec, nombre_list, tiempo_comparacion, nF)



# ---------------------------------------------------------------------

#   # Graficas de casos de iterativos
# # iteraciones_df = pd.read_excel(nombre_clave + '_iteraciones.xlsx')
# # ntiempos = iteraciones_df['Unnamed: 0'].count()
# # del iteraciones_df['Unnamed: 0']
# # tiempo = iteraciones_df['NIT']

# mpnus_mat = np.genfromtxt(nombre_clave + '_mpite.csv', delimiter=',')

# # Obtener datos de casos particulares
# mpFnu_mat = np.empty((0, nc_t))
# mpinnu_mat = np.empty((0, nc_t))
# mporgnu_mat = np.empty((0, nc_t))
# for i in range(mpnus_mat.shape[0]):
    
#     mpnus_vec = mpnus_mat[i, :]
#     mpFnu_vec, mpinnu_vec, mporgnu_vec = ncg.deUnoaTres(mpnus_vec)
#     mpFnu_mat = np.append(mpFnu_mat, np.array([mpFnu_vec.tolist()]), axis=0)
#     mpinnu_mat = np.append(mpinnu_mat, np.array([mpinnu_vec.tolist()]), axis=0)
#     mporgnu_mat = np.append(mporgnu_mat, np.array([mporgnu_vec.tolist()]), axis=0)

# ntiempos = mpnus_mat.shape[0]
# tiempo = np.arange(0, mpnus_mat.shape[0], 1)

# clave_grafica = 'pseudopresion_NF'
# unidades = ' [psi2/cp]'
# val_min = mpnus_mat.min()
# val_max = mpnus_mat.max()
# dina_mat = mpFnu_mat # aqui
# ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
# ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)

# clave_grafica = 'pseudopresion_in'
# dina_mat = mpinnu_mat
# ncg.gifPlanos3D(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)
# ncg.gifPlanos3DTodo(nc_x, nc_y, nc_z, xc_vec, yc_vec, zc_vec, ntiempos, tiempo, dina_mat, clave_grafica, unidades, nombre_clave, val_max)


# ---------------------------------------------------------------------




# import winsound
# duration = 1000  # milliseconds
# freq = 440  # Hz
# winsound.Beep(freq, duration)













