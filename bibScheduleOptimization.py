# -*- coding: utf-8 -*-
"""
Created on Wed Jul 12 20:34:39 2023

@author: Rosa María Mariscal Romero
"""

import numpy as np
import datetime as date
import calendar
import pandas as pd

def contacamio0(practicas_df, i, dia_df, cond_camio, list_camio):
    
    if practicas_df['No. Días de Práctica'][i] == 1:
        
        conta = 0
        while (dia_df['dia_semana_num'][conta] == 0 or dia_df['dia_semana_num'][conta] == 1 or dia_df['dia_semana_num'][conta] == 2 or dia_df['dia_ocp_camio'][conta] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 2:
        
        conta = 1
        while (dia_df['dia_semana_num'][conta] == 0 or dia_df['dia_semana_num'][conta] == 1 or dia_df['dia_semana_num'][conta] == 2 or dia_df['dia_semana_num'][conta] == 4 or dia_df['dia_semana_num'][conta] == 6 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 3:
        
        conta = 2
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 4:
        
        conta = 3
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 5:
        
        conta = 4
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 6:
        
        conta = 5
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 7:
        
        conta = 6
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 8:
        
        conta = 7
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 9:
        
        conta = 8
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 10:
        
        conta = 9
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 11:
        
        conta = 10
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1 or dia_df['dia_ocp_camio'][conta - 10] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 12:
        
        conta = 11
        while (dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1 or dia_df['dia_ocp_camio'][conta - 10] == 1 or dia_df['dia_ocp_camio'][conta - 11] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    return conta

def contabus0(practicas_df, i, dia_df):
    
    if practicas_df['No. Días de Práctica'][i] == 1:
        
        conta = 0
        while dia_df['dia_semana_num'][conta] == 0 or dia_df['dia_semana_num'][conta] == 1 or dia_df['dia_semana_num'][conta] == 2 or dia_df['dia_ocp_bus'][conta] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 2:
        
        conta = 1
        while dia_df['dia_semana_num'][conta] == 0 or dia_df['dia_semana_num'][conta] == 1 or dia_df['dia_semana_num'][conta] == 2 or dia_df['dia_semana_num'][conta] == 4 or dia_df['dia_semana_num'][conta] == 6 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 3:
        
        conta = 2
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 4:
        
        conta = 3
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 5:
        
        conta = 4
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 6:
        
        conta = 5
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 7:
        
        conta = 6
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 8:
        
        conta = 7
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 9:
        
        conta = 8
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 10:
        
        conta = 9
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 11:
        
        conta = 10
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1 or dia_df['dia_ocp_bus'][conta - 10] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 12:
        
        conta = 11
        while dia_df['dia_semana_num'][conta] != 4 or dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1 or dia_df['dia_ocp_bus'][conta - 10] == 1 or dia_df['dia_ocp_bus'][conta - 11] == 1:
            
            conta = conta + 1
    
    return conta

def contacamio(practicas_df, i, dia_df, cond_camio, list_camio):
    
    if practicas_df['No. Días de Práctica'][i] == 1:
        
        conta = 0
        while (dia_df['dia_ocp_camio'][conta] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 2:
        
        conta = 1
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 3:
        
        conta = 2
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 4:
        
        conta = 3
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 5:
        
        conta = 4
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 6:
        
        conta = 5
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 7:
        
        conta = 6
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 8:
        
        conta = 7
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 9:
        
        conta = 8
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 10:
        
        conta = 9
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 11:
        
        conta = 10
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1 or dia_df['dia_ocp_camio'][conta - 10] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 12:
        
        conta = 11
        while (dia_df['dia_ocp_camio'][conta] == 1 or dia_df['dia_ocp_camio'][conta - 1] == 1 or dia_df['dia_ocp_camio'][conta - 2] == 1 or dia_df['dia_ocp_camio'][conta - 3] == 1 or dia_df['dia_ocp_camio'][conta - 4] == 1 or dia_df['dia_ocp_camio'][conta - 5] == 1 or dia_df['dia_ocp_camio'][conta - 6] == 1 or dia_df['dia_ocp_camio'][conta - 7] == 1 or dia_df['dia_ocp_camio'][conta - 8] == 1 or dia_df['dia_ocp_camio'][conta - 9] == 1 or dia_df['dia_ocp_camio'][conta - 10] == 1 or dia_df['dia_ocp_camio'][conta - 11] == 1) and conta < dia_df[dia_df.columns[0]].count() - 1:
            
            conta = conta + 1
    
    return conta

def contabus(practicas_df, i, dia_df):
    
    if practicas_df['No. Días de Práctica'][i] == 1:
        
        conta = 0
        while dia_df['dia_ocp_bus'][conta] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 2:
        
        conta = 1
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 3:
        
        conta = 2
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 4:
        
        conta = 3
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 5:
        
        conta = 4
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 6:
        
        conta = 5
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 7:
        
        conta = 6
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 8:
        
        conta = 7
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 9:
        
        conta = 8
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 10:
        
        conta = 9
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 11:
        
        conta = 10
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1 or dia_df['dia_ocp_bus'][conta - 10] == 1:
            
            conta = conta + 1
    
    elif practicas_df['No. Días de Práctica'][i] == 12:
        
        conta = 11
        while dia_df['dia_ocp_bus'][conta] == 1 or dia_df['dia_ocp_bus'][conta - 1] == 1 or dia_df['dia_ocp_bus'][conta - 2] == 1 or dia_df['dia_ocp_bus'][conta - 3] == 1 or dia_df['dia_ocp_bus'][conta - 4] == 1 or dia_df['dia_ocp_bus'][conta - 5] == 1 or dia_df['dia_ocp_bus'][conta - 6] == 1 or dia_df['dia_ocp_bus'][conta - 7] == 1 or dia_df['dia_ocp_bus'][conta - 8] == 1 or dia_df['dia_ocp_bus'][conta - 9] == 1 or dia_df['dia_ocp_bus'][conta - 10] == 1 or dia_df['dia_ocp_bus'][conta - 11] == 1:
            
            conta = conta + 1
    
    return conta

def ScheduleOptimization(sem_nom, sem_ini, sem_fin, list_camio, list_bus, sem_tipo, no_con_camio, no_con_bus):
    
    list_fecha = np.arange(sem_ini, sem_fin + date.timedelta(days=1), date.timedelta(days=1)).astype(date.datetime) # np.arange(sem_ini, sem_fin + 1, date.timedelta(days=1)
    
    aux_num = np.zeros((len(list_bus) + len(list_camio), len(list_fecha)))
    aux_list = []
    for i in range (len(list_bus)):
        
        aux_list.append(str(i) + '_' + str(list_bus[i]))
    for i in range (len(list_camio)):
        
        aux_list.append(str(i) + '_' + str(list_camio[i]))
    calendario_df = pd.DataFrame(aux_num, columns=list_fecha, index=aux_list)
    fecha_list = []
    transporte_list = []
    practica_list = []
    
    dia = []
    
    for i in range(len(list_fecha)): # 1): # 
        
        dia_id = i
        año_escolar = sem_nom
        dia_fecha = list_fecha[i]
        dia_mes = calendar.month_name[dia_fecha.month]
        dia_dia = dia_fecha.day
        dia_semana_num = dia_fecha.weekday()
        dia_semana_nom = dia_fecha.strftime("%A")
        dia_ocp_bus = 0
        dia_ocp_camio = 0
        dia.append([dia_id, año_escolar, dia_fecha, dia_mes, dia_dia, dia_semana_num, dia_semana_nom, dia_ocp_bus, dia_ocp_camio])
    
    dia_df = pd.DataFrame(dia, columns=['dia_id', 'año_escolar', 'dia_fecha', 'dia_mes', 'dia_dia', 'dia_semana_num', 'dia_semana_nom', 'dia_ocp_bus', 'dia_ocp_camio'])
    dia_df = dia_df.sort_values(by='dia_id', ascending=False)
    dia_df.reset_index(drop=True, inplace=True)
    #print(dia_df)
    
    cond_bus = np.zeros(len(list_fecha))
    cond_camio = np.zeros(len(list_fecha))
    mat_trans_bus = np.zeros((len(list_fecha), len(list_bus)))
    mat_trans_camio = np.zeros((len(list_fecha), len(list_camio)))
    
    practicas_df = pd.read_excel('Listado_Practicas.xlsx')
    practicas_df = practicas_df.sort_values(by='NÚMERO PRÁCTICA', ascending=False)
    practicas_df.reset_index(drop=True, inplace=True)
    practicas_df = practicas_df.sort_values(by='Destino', kind='mergesort')
    practicas_df.reset_index(drop=True, inplace=True)
    practicas_df = practicas_df.sort_values(by='Asignatura', kind='mergesort')
    practicas_df.reset_index(drop=True, inplace=True)
    practicas_df = practicas_df.sort_values(by='Semestre', kind='mergesort')
    practicas_df.reset_index(drop=True, inplace=True)
    #print(practicas_df)
    
    #practica_prom = round(np.mean(practicas_df['No. Días de Práctica'].to_numpy()), 0)
    #pasajeros_prom = round(np.mean(practicas_df['Total de Pasajeros'].to_numpy()), 0)
    # dia_inicio = 7 - practica_prom
    pasajeros_lim = np.max(list_camio)
    no_datos = practicas_df[practicas_df.columns[0]].count()
    
    salida_cols = []
    for col in practicas_df.columns:
        
        salida_cols.append(col)
    
    salida_cols.append('NoPractica') # 
    salida_cols.append('PracticasTotales') #
    salida_cols.append('TipoConductor') #
    salida_cols.append('ConductorID') #
    salida_cols.append('TipoTransporte')
    salida_cols.append('TransporteID')
    salida_cols.append('AñoEscolar')
    salida_cols.append('TipoSemestre') #
    salida_cols.append('DiaPractica')
    salida_cols.append('DiaID') #
    salida_cols.append('Fecha')
    salida_cols.append('Mes')
    salida_cols.append('Dia')
    salida_cols.append('NoDiaSemana') #
    salida_cols.append('NombreDiaSemana')
    salida_cols.append('Fecha Inicio')
    salida_cols.append('Fecha Final')
    salida_cols.append('Unir')
    
    salida = []
    
    #practicas_df.to_excel("practicas_df.xlsx")
    
    Asig_prev = 'asig_prev'
    AñoEscolar = sem_nom
    TipoSemestre = sem_tipo
    for i in range(no_datos): # 1): # 
        
        if practicas_df['Asignatura'][i] != Asig_prev:
            
            conta = 0
            while practicas_df['Asignatura'][conta] == practicas_df['Asignatura'][i]:
                
                conta = conta + 1
            PracticasTotales = conta
            NoPractica = 1
            
        else:
            
            NoPractica = NoPractica + 1
        
        if practicas_df['Total de Pasajeros'][i] <= pasajeros_lim: # caso camio
            
            conta = contacamio(practicas_df, i, dia_df, cond_camio, list_camio)
            
            noDia = conta
            # print((sem_fin - sem_ini).days + 1, conta, (sem_fin - sem_ini).days + 1 - conta)
            # print(dia_df[dia_df.columns[0]].count())
            # print(conta + 1 , dia_df['dia_semana_nom'][conta + 1])
            
            TipoConductor = 'conductor de camioneta'
            
            ConductorID = '1 conductor'
            
            TipoTransporte = 'camioneta'
            
            conta = 0
            while (mat_trans_camio[noDia, conta] == 1 or list_camio[conta] < practicas_df['Total de Pasajeros'][i]) and np.mean(mat_trans_camio[noDia, (conta + 1):len(list_camio)]) < 1: # 
                
                conta = conta + 1
            tranID_1 = conta
            mat_trans_camio[noDia, tranID_1] = 1
            
            TransporteID = str(tranID_1) + '_' + str(list_camio[tranID_1])
            
            cond_camio[noDia] = cond_camio[noDia] + 1
            
            if cond_camio[noDia] == no_con_camio:
                
                dia_df['dia_ocp_camio'][noDia] = 1
            
            # print(TransporteID)
            
            caso1 = 0
            
        else: # caso Bus
            
            if practicas_df['Total de Pasajeros'][i] > np.max(list_bus):
                
                pasajeros_restantes = np.max(list_bus)
            else:
                
                pasajeros_restantes = practicas_df['Total de Pasajeros'][i]
            
            noDia = contabus(practicas_df, i, dia_df)
            # print(conta, dia_df['dia_semana_nom'][conta])
            
            TipoConductor = 'conductor de bus'
            
            ConductorID = '1 conductor'
            
            TipoTransporte = 'Bus'
            
            conta = 0
            while (mat_trans_bus[noDia, conta] == 1 or list_bus[conta] < pasajeros_restantes) and np.mean(mat_trans_bus[noDia, (conta + 1):len(list_bus)]) < 1:
                
                conta = conta + 1
            tranID_1 = conta
            mat_trans_bus[noDia, tranID_1] = 1
            
            TransporteID = str(tranID_1) + '_' + str(list_bus[tranID_1])
            
            cond_bus[noDia] = cond_bus[noDia] + 1
            
            if cond_bus[noDia] == no_con_bus:
                
                dia_df['dia_ocp_bus'][noDia] = 1
            
            #print(TransporteID)
            
            caso1 = 1
        
        for j in range(practicas_df['No. Días de Práctica'][i]):
            
            DiaPractica = j + 1
            
            DiaID = dia_df['dia_id'][noDia - j] + 1
            
            if caso1 == 0:
                
                mat_trans_camio[noDia - j, tranID_1] = 1
                
                cond_camio[noDia - j] = cond_camio[noDia - j] + 1
                
                if cond_camio[noDia - j] == no_con_camio:
                    
                    dia_df['dia_ocp_camio'][noDia - j] = 1
                
            else:
                
                mat_trans_bus[noDia - j, tranID_1] = 1
                
                cond_bus[noDia - j] = cond_bus[noDia - j] + 1
                
                if cond_bus[noDia - j] == no_con_bus:
                    
                    dia_df['dia_ocp_bus'][noDia - j] = 1
            
            Fecha_inicio = dia_df['dia_fecha'][noDia]
            Fecha_fin = dia_df['dia_fecha'][noDia] + date.timedelta(int(practicas_df['No. Días de Práctica'][i]) - 1)
            
            Fecha = dia_df['dia_fecha'][noDia - j]
            Mes = dia_df['dia_mes'][noDia - j]
            Dia = dia_df['dia_dia'][noDia - j]
            NoDiaSemana = dia_df['dia_semana_num'][noDia - j]
            NombreDiaSemana = dia_df['dia_semana_nom'][noDia - j]
            Unir = 0
            
            salida.append([practicas_df['NÚMERO PRÁCTICA'][i], practicas_df['Asignatura'][i], practicas_df['Semestre'][i], practicas_df['N.A.'][i], practicas_df['Apellido Paterno'][i], practicas_df['Apellido Materno'][i], practicas_df['Nombre (s)'][i], practicas_df['Total de Pasajeros'][i], practicas_df['Destino'][i], practicas_df['No. Días de Práctica'][i], NoPractica, PracticasTotales, TipoConductor, ConductorID, TipoTransporte, TransporteID, AñoEscolar, TipoSemestre, DiaPractica, DiaID, Fecha, Mes, Dia, NoDiaSemana, NombreDiaSemana, Fecha_inicio, Fecha_fin, Unir])
            
            if calendario_df[Fecha][TransporteID] == 0:
                
                calendario_df[Fecha][TransporteID] = practicas_df['NÚMERO PRÁCTICA'][i]
            else:
                
                fecha_list.append(Fecha)
                transporte_list.append(TransporteID)
                practica_list.append(practicas_df['NÚMERO PRÁCTICA'][i])
        
        Asig_prev = practicas_df['Asignatura'][i]
    
    for i in range(len(fecha_list)):
        
        conta = len(calendario_df.index) - 1
        while calendario_df[fecha_list[i]][calendario_df.index[conta]] != 0:
            
            conta = conta - 1
        
        calendario_df[fecha_list[i]][calendario_df.index[conta]] = practica_list[i]
    
    calendario_df.to_excel("calendario.xlsx")
    
    salida_df = pd.DataFrame(salida, columns=salida_cols)
    
    # salida_df.to_excel("programacion.xlsx")
    
    salida_df = salida_df.sort_values(by='No. Días de Práctica', kind='mergesort')
    salida_df.reset_index(drop=True, inplace=True)    
    salida_df = salida_df.sort_values(by='Total de Pasajeros', kind='mergesort')
    salida_df.reset_index(drop=True, inplace=True)    
    salida_df = salida_df.sort_values(by='Destino', kind='mergesort')
    salida_df.reset_index(drop=True, inplace=True)
    salida_df = salida_df[salida_df['DiaPractica'] == 1]
    salida_df.reset_index(drop=True, inplace=True)    
    
    columns_to_ignore = ['NoPractica', 'PracticasTotales', 'TipoConductor', 'ConductorID', 'TipoSemestre', 'DiaPractica', 'DiaID', 'Fecha', 'Mes', 'Dia', 'NoDiaSemana', 'NombreDiaSemana']
    salida_df = salida_df.drop(columns=columns_to_ignore, inplace=False).copy(deep=True)    
    
    bus_max = max(list_bus)
    for i in range(1, no_datos - 1):
        
        if salida_df['Destino'][i] == salida_df['Destino'][i - 1] and (salida_df['Total de Pasajeros'][i] + salida_df['Total de Pasajeros'][i - 1]) <= bus_max:
            
            salida_df['Unir'][i] = 1
        else:
            
            if salida_df['Destino'][i] == salida_df['Destino'][i + 1] and (salida_df['Total de Pasajeros'][i] + salida_df['Total de Pasajeros'][i + 1]) <= bus_max:
                
                salida_df['Unir'][i] = 1
    if salida_df['Destino'][0] == salida_df['Destino'][1] and (salida_df['Total de Pasajeros'][0] + salida_df['Total de Pasajeros'][1]) <= bus_max:
        
        salida_df['Unir'][0] = 1
    
    if salida_df['Destino'][no_datos - 1] == salida_df['Destino'][no_datos - 2] and (salida_df['Total de Pasajeros'][no_datos - 1] + salida_df['Total de Pasajeros'][no_datos - 2]) <= bus_max:
        
        salida_df['Unir'][no_datos - 1] = 1
    
    salida_df.to_excel("programacion.xlsx")
    
    return "listo"
































