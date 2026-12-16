#Automated diffraction characterisation code
#
#
#Main code writen by Mr Harrison Taylor and Dr Michael Jones, 2025, as part of a QUT MY-RES project
#Additialal code written by Dr Michael Jones 2024 to 2026
#mw.jones@qut.edu.au
#
#

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve
from functools import partial
import scipy.signal.windows as signal
import xraydb
import random
from pathlib import Path
import glob
import os
import sys
import warnings
from pybaselines import Baseline
warnings.filterwarnings("ignore")

'''
Data required for PIXL data:

-----------------------------------------------------------
-----------------------------------------------------------
FROM PIXLISE:
--In PIXILSE you need to have an AB quantification selected.

Spectra Data
{scan number}-raw-spectra-All Points-Normal.csv
-- In PIXILSE Export Data: 
	Select "Raw Spectral Data per PMC by ROI.csv"

Oxide Data
{scan number}-All Points-expression-values.csv 
-- In PIXILSE Export Data: 
	Regions = All Points in Built-in ROIs
	Expressions = select "BestExportGroupSmall" in Expression Groups, add all and apply. 
	Select "ROI Expression Values.csv"
	Select "Single CSV for per Region"

The data is required to be in one folder for each scan -- no doubles!

-----------------------------------------------------------
-----------------------------------------------------------
FROM PDS

##### = 5 digit sol, e.g., 00257

Oxide data for noise thresholds is in the data_oxides_pmc folder, the file required is the combined csv, which contains 000rqc e.g., "ps__0257_0689790785_000rqc__00800000890639430000___j01.csv"
https://pds-geosciences.wustl.edu/m2020/urn-nasa-pds-mars2020_pixl/data_oxides_pmc/sol_#####/

Spectra data is the processed_data folder, the file required is the csv that contains 000rfs e.g., "ps__0257_0689790785_000rfs__00800000890639430007___j02.csv"
https://pds-geosciences.wustl.edu/m2020/urn-nasa-pds-mars2020_pixl/data_processed/sol_#####/

The data is required to be in one folder for each scan -- no doubles!

PDS data needs to be used in conjuction with PIQUANT to ensure the calibrations are correct.

-----------------------------------------------------------
-----------------------------------------------------------
FOR SIMULATIONS:
"Simulated_Dourbes_Diffraction_cal_data.csv"
"Simulated_Dourbes_Diffraction_poisson_noise_width_detA.csv"
"Simulated_Dourbes_Diffraction_poisson_noise_width_detB.csv"

These three files need to be in the same base folder - there is no oxide data for the simulation


'''

plot_flag = 2 # set to - 1 to just view the plots
#usage: 
#plot_flag = -1 -> plots are displayed but no output or plots are saved
#plot_flag = 0 -> output is saved and no plots displayed or saved
#plot_flag = 1 -> output is saved and plots are displayed but not saved
#plot_flag = 2 -> output and plots are saved - plots are displayed
#plot_flag = 3 -> output and plots are saved - plots are not displayed




input_data = 'simulation' #options: 'PIXL', 'simulation'

intensity_correction = 'no' #options, 'yes', 'no'

if input_data == 'PIXL':
	base_dir = 'path to base directory'

if input_data == 'simulation':
	base_dir = 'path to base directory'

FWHM_to_Sigma = 1.0 / (2 * np.sqrt(2 * np.log(2)))

#-----------------------------------------------------------#
#load in a whole lot of functions
#-----------------------------------------------------------#

def line(x, m, c):
	return (m*x)+c

#used to get the fluorescent peak positions, widths, and intensities. Used in both the width-difference spectrum and intensitiy normalisation
def peak_fitting(Energy, Spectra, EnergyFloat, low_width = 0.2, high_width = 5, Fit_Elements = "full", Fit_Lines = "full"):

	if not isinstance(Spectra, np.ndarray):
		Spectra = Spectra.to_numpy()

	OutPut = pd.DataFrame(columns=["Element","Line", "Energy (keV)", "Intensity", "Intensity Std", "Width (keV)", "Width Std", "Expected Width", "Energy Shift", "Energy Shift Error"])
	
	#allow to pass a default or specifc set of elements and lines.
	if Fit_Elements == "full":
		Elements = ['Si', 'P', 'S', 'K', 'Ca', 'Ti', 'Cr', 'Mn', 'Fe'] #should I include the Fe Ka pileup at 2 x Fe Ka?
	else:
		Elements = Fit_Elements

	Ka_Elements = ['K', 'Cr', 'Mn'] #elements to only fit the Ka to.
	
	if Fit_Lines == "full":
		Line_Names = ['Ka', 'Kb']
	else:
		Line_Names = Fit_Lines

	n_points_min = 20 #minimum number of points in the fit
	n_points_max = 40 #maximum number if points in the fit
	OutPutPlot = pd.DataFrame(columns=["Element", "Line", "Fit_Spectra"]).astype(object)
	Kab_Elements = []
	for e in range(len(Elements)):
	
		#Seperate if statement for the three cases. 
		#1: Ka and Kb are too close to fit seperately, so combine (Z < 18); 
		#2: Ka and Kb are fitted seprately (Z > 18), and don't overlap with a larger peak; 
		#3, Ka and Kb are fitted seprately (Z > 18), but the Kb overlaps with the Ka of another element so only fit Ka

		if xraydb.atomic_number(Elements[e]) < 18: #combine the Ka and Kb lines
			Line_a, Line_b, Line_mean_Energy, Spacing = emission_line_energies(Elements[e], 'K') #alpha and beta line energies, and the spacing between all the individual lines
			expected_fwhm = 0.16
			idx_1 = np.argmin(np.abs(Energy-(Line_mean_Energy-expected_fwhm/2))) #model the low Z elements as 120 eV width
			idx_2 = np.argmin(np.abs(Energy-(Line_mean_Energy+expected_fwhm/2)))
			idx_1, idx_2 = idx_limits(idx_1, idx_2, n_points_min, n_points_max)
			try:
				K_Lines, popt, pcov, fitting_function = emission_line_fixed_fit(Elements[e], 'K', Energy[idx_1:idx_2], Spectra[idx_1:idx_2], EnergyFloat, low_width, high_width)
				if len(popt) == 3:
					energy_shift = popt[-1]
					energy_shift_error = np.sqrt(np.diag(pcov))[-1]
				else:
					energy_shift = 0
					energy_shift_error = 0
				
				OutPut.loc[len(OutPut)] = [Elements[e], 'Ka', Line_mean_Energy, popt[0]*np.sum(K_Lines[:,1]), np.sqrt(np.diag(pcov))[0]*np.sum(K_Lines[:,1]), popt[1]/FWHM_to_Sigma, np.sqrt(np.diag(pcov))[1]/FWHM_to_Sigma, expected_fwhm, energy_shift, energy_shift_error]
				OutPutPlot.loc[len(OutPutPlot)] = {"Element":Elements[e],"Line":"Ka", "Fit_Spectra":fitting_function(Energy, *popt)}
			except(RuntimeError):
				continue

		elif (xraydb.atomic_number(Elements[e]) > 18) and (Elements[e] not in Ka_Elements): #fit the Ka and Kb lines seperately
			Line_a, Line_b, Line_mean_Energy, Spacing = emission_line_energies(Elements[e], 'K') #alpha and beta line energies, and the spacing between all the individual lines
			expected_fwhm = 0.16
			Kab_Elements.append(Elements[e])
			Range = np.abs(Line_b - Line_a)
			Line_Energies = [Line_a, Line_b]
			for i in range(len(Line_Names)):
				idx_1 = np.argmin(np.abs(Energy-(Line_Energies[i]-Range/2)))
				idx_2 = np.argmin(np.abs(Energy-(Line_Energies[i]+Range/2)))
				idx_1, idx_2 = idx_limits(idx_1, idx_2, n_points_min, n_points_max)
				try:
					K_Lines, popt, pcov, fitting_function = emission_line_fixed_fit(Elements[e], Line_Names[i], Energy[idx_1:idx_2], Spectra[idx_1:idx_2], EnergyFloat, low_width, high_width)
					if len(popt) == 3:
						energy_shift = popt[-1]
						energy_shift_error = np.sqrt(np.diag(pcov))[-1]
					else:
						energy_shift = 0
						energy_shift_error = 0

					OutPutPlot.loc[len(OutPutPlot)] = {"Element":Elements[e],"Line":Line_Names[i], "Fit_Spectra":fitting_function(Energy, *popt)}
					OutPut.loc[len(OutPut)] = [Elements[e], Line_Names[i], Line_Energies[i], popt[0]*np.sum(K_Lines[:,1]), np.sqrt(np.diag(pcov))[0]*np.sum(K_Lines[:,1]), popt[1]/FWHM_to_Sigma, np.sqrt(np.diag(pcov))[1]/FWHM_to_Sigma, expected_fwhm, energy_shift, energy_shift_error]
				except(RuntimeError):
					continue

		elif Elements[e] in Ka_Elements: #the K and Mn Kb overlap too closely with the Ka from Ca, Fe, so only fit the Ka.
			Line_a, Line_b, Line_mean_Energy, Spacing = emission_line_energies(Elements[e], 'K') #alpha and beta line energies, and the spacing between all the individual lines
			expected_fwhm = 0.16
			Range = np.abs(Line_b - Line_a)
			Line_Energies = Line_a
			idx_1 = np.argmin(np.abs(Energy-(Line_Energies-Range/2)))
			idx_2 = np.argmin(np.abs(Energy-(Line_Energies+Range/2)))
			idx_1, idx_2 = idx_limits(idx_1, idx_2, n_points_min, n_points_max)
			try:
				K_Lines, popt, pcov, fitting_function = emission_line_fixed_fit(Elements[e], Line_Names[0], Energy[idx_1:idx_2], Spectra[idx_1:idx_2], EnergyFloat,low_width, high_width)
				if len(popt) == 3:
					energy_shift = popt[-1]
					energy_shift_error = np.sqrt(np.diag(pcov))[-1]
				else:
					energy_shift = 0
					energy_shift_error = 0
				
				OutPut.loc[len(OutPut)] = [Elements[e], 'Ka', Line_a, popt[0]*np.sum(K_Lines[:,1]), np.sqrt(np.diag(pcov))[0]*np.sum(K_Lines[:,1]), popt[1]/FWHM_to_Sigma, np.sqrt(np.diag(pcov))[1]/FWHM_to_Sigma, expected_fwhm, energy_shift, energy_shift_error]
				OutPutPlot.loc[len(OutPutPlot)] = {"Element":Elements[e],"Line":Line_Names[0], "Fit_Spectra":fitting_function(Energy, *popt)}
			except(RuntimeError):
				continue	

	return [OutPut, OutPutPlot, Kab_Elements]

#used in the peak_fitting function to limit the fit range.
def idx_limits(idx_1, idx_2, n_points_min, n_points_max):
	idx_range = idx_2-idx_1
	if idx_range < n_points_min: #make sure at least n_points_min are in the fit
		idx_1 = np.round(idx_1 - (n_points_min-idx_range)/2).astype(int)
		idx_2 = np.round(idx_2 + (n_points_min-idx_range)/2).astype(int)
	if idx_range > n_points_max: #make sure no more than n_points_max are in the fit
		idx_1 = np.round(idx_1 + (idx_range-n_points_max)/2).astype(int)
		idx_2 = np.round(idx_2 - (idx_range-n_points_max)/2).astype(int)
	return idx_1, idx_2

#simply get the data from xraydb and puts the stuff that is required in an array for the peak_fitting function.
def emission_line_energies(Element, Line):
	
	if Line == 'K':
		Lines = xraydb.xray_lines(Element, Line)
		Ka_Data=[]
		Kb_Data=[]
		
		for k in range(len(list(Lines))):
			
			Energies=Lines.get(list(Lines)[k])[0]/1000
			Intensity=Lines.get(list(Lines)[k])[1]

			if 'Ka' in list(Lines.keys())[k]:
				Ka_Data.append([Energies,Intensity])
			elif 'Kb' in list(Lines.keys())[k]:
				Kb_Data.append([Energies,Intensity])
		
		Ka_Lines = np.asarray(Ka_Data)
		Ka_Energy = np.average(Ka_Lines[:,0],weights=Ka_Lines[:,1])
		if any(Kb_Data):
			Kb_Lines = np.asarray(Kb_Data)
			Kb_Energy = np.average(Kb_Lines[:,0],weights=Kb_Lines[:,1])

			K_mean_Energy = np.average(np.vstack((Ka_Lines,Kb_Lines))[:,0],weights=np.vstack((Ka_Lines,Kb_Lines))[:,1])

			EnergySpacing = np.diff(np.vstack((Ka_Lines,Kb_Lines))[:,0])

		else:
			K_mean_Energy = Ka_Energy
			EnergySpacing = np.diff(Ka_Lines[:,0])
			Kb_Energy = 0

		return Ka_Energy, Kb_Energy, K_mean_Energy, EnergySpacing

	elif Line == 'L':
		Lines = xraydb.xray_lines(Element)
		L_Data=[]
 
		for k in range(len(list(Lines))):
			
			Energies=Lines.get(list(Lines)[k])[0]/1000
			Intensity=Lines.get(list(Lines)[k])[1]

			if 'L' in list(Lines.keys())[k]:
				L_Data.append([Energies,Intensity])        
		L_Lines = np.asarray(L_Data)
		L_Energy = np.average(L_Lines[:,0],weights=L_Lines[:,1])

		EnergySpacing = np.diff(L_Lines[:,0])
		
		return np.min(L_Lines[:,0]), np.max(L_Lines[:,0]), L_Energy, EnergySpacing

#the curve fit routine used by the peak_fitting function.
def emission_line_fixed_fit(Element, Line_Name, Energy, Spectra, EnergyFloat, low_width, high_width): #EnergyFloat is the amount in keV to allow the energy for each peak to float by

	K_Lines, line_names = get_line_array(Element, Line_Name)

	intensity_guess = max_peak_intensity(K_Lines, Energy, Spectra)
	expected_fwhm = 0.16 * FWHM_to_Sigma
	if EnergyFloat ==0:
		p0 = [intensity_guess, expected_fwhm] #need to have the guess for a1, sigma at the start of params.
		bounds_lower = [0.2*intensity_guess, expected_fwhm * low_width] #bound the widths to between 50 and 500 eV
		bounds_upper = [10*intensity_guess, expected_fwhm * high_width]
		fitting_function = partial(multi_gauss_fixed_Lines_float_E, amplitudes = K_Lines[:,1], positions = K_Lines[:,0])
		popt, pcov = curve_fit(fitting_function, Energy, Spectra, p0=p0, bounds=(bounds_lower, bounds_upper))
	else:
		p0 = [intensity_guess, expected_fwhm, 0] #need to have the guess for a1, sigma, delta_E at the start of params.
		bounds_lower = [0.2*intensity_guess, expected_fwhm * low_width, -EnergyFloat] #bound the widths to between 50 and 500 eV
		bounds_upper = [10*intensity_guess, expected_fwhm * high_width, EnergyFloat]

		fitting_function = partial(multi_gauss_fixed_Lines_float_E, amplitudes = K_Lines[:,1], positions = K_Lines[:,0])
		popt, pcov = curve_fit(fitting_function, Energy, Spectra, p0=p0, bounds=(bounds_lower, bounds_upper))
	
	return K_Lines, popt, pcov, fitting_function

#find the maximum intneisity in a peak - used in seeding fits for the peak_fitting function
def max_peak_intensity(K_Lines, Energy, Spectra):   
	intensity = np.zeros(len(K_Lines))
	for i in range(len(K_Lines)):
		intensity[i] = Spectra[np.argmin(np.abs(Energy-K_Lines[i,0]))]
	max_intensity = np.max((np.max(intensity), 1e-9))
	return max_intensity

#gets some useful numbers from xraydb for the emission_line_fixed_fit function - can probably be combined with the emission_line_energies functions but seperate for now
def get_line_array(Element, Line_Name):
	Lines = xraydb.xray_lines(Element)

	K_Data=[]
	line_names = []

	for k in range(len(list(Lines))):
		
		Energies=Lines.get(list(Lines)[k])[0]/1000
		Intensity=Lines.get(list(Lines)[k])[1]


		if Line_Name in list(Lines.keys())[k]:
			K_Data.append([Energies,Intensity])
			line_names.append(list(Lines.keys())[k][:2])
	return np.asarray(K_Data), line_names


#Gaussian function for a set of emission lines allowing the energy of the line set to float, used in the emission_line_fixed_fit function
def multi_gauss_fixed_Lines_float_E(x, *params, amplitudes, positions):
	a1=params[0]
	sigma = params[1]

	if len(params)==3:
		x_offset = params[2]
	else:
		x_offset = 0

	n = len(amplitudes)
	y = np.zeros_like(x)
	for i in range(n):
		a = amplitudes[i]
		x0 = positions[i]
		y = y + ( a * a1 * np.exp( -(x - x0 + x_offset)**2 / (2 * sigma**2) ) )
	return y

# #fit alpha and bet as pairs to check the ratios.
# def intenstiy_ratio_pair(OutPutA, OutPutB):
# 	Table_A = OutPutA_pair[0]
# 	Table_B = OutPutB_pair[0]

# 	#only keep the fits where the fit relative error sums to 0.05
# 	Good_A = Table_A[(Table_A['Intensity ratio']-0.1*Table_A['Intensity ratio']<Table_A['Expected ratio']) & (Table_A['Intensity ratio']+0.1*Table_A['Intensity ratio']>Table_A['Expected ratio'])]
# 	Good_B = Table_B[(Table_B['Intensity ratio']-0.1*Table_B['Intensity ratio']<Table_B['Expected ratio']) & (Table_B['Intensity ratio']+0.1*Table_B['Intensity ratio']>Table_B['Expected ratio'])]

# 	return Table_A, Table_B

#get the expected FWHM for a given detector and energy used in the fit and find diffraction functions
def fwhm_expected(E_keV, poptA_Bulk_Widths, poptB_Bulk_Widths):

	popt = list(np.min((poptA_Bulk_Widths, poptB_Bulk_Widths), axis = 0))
	
	return sqrt_fit(E_keV, popt[0], popt[1])

#Gaussian function
def gauss_function (x, a, x0, sigma):
	return (a * np.exp(-(x - x0)**2 / (2 * sigma**2)))

#basic multiple Gaussian function.
def multi_gauss(x, *params):
	n = int(len(params) / 3)
	y = np.zeros_like(x)
	for i in range(n):
		a, mu, sigma = params[3*i:3*(i+1)]
		y += gauss_function(x, a, mu, sigma)
	return y

#sqrt fit for the detector energy resolution as a function of energy
def sqrt_fit(x, f, b): #energy needs to be in eV
	if np.max(x) > 500: #this would mean energy is in eV
		return 2.35 * np.sqrt(f * np.maximum(0, x) + b ) 
	else:
		x_keV = x*1000
		return (2.35 * np.sqrt(f * np.maximum(0, x_keV) + b )) /1000	

#matched filter used to smooth noise in the difference spectrum
def matched_gaussian_filter(diff_signed, channel_width_keV, FWHM_detector = 0.1):
  
	Sigma_detector = FWHM_detector * FWHM_to_Sigma  

	half_width_keV = 4 * Sigma_detector #the width of the convolution filter.
	
	convbins_keV = np.arange(-1 * half_width_keV, 1 * half_width_keV + channel_width_keV, channel_width_keV)
	ConvGauss = np.exp(-(convbins_keV) ** 2 / (2 * (Sigma_detector** 2)))
	ConvGauss /= np.sum(ConvGauss**2)

	return fftconvolve(diff_signed, ConvGauss, mode='same')

def width_mismatch(Peak_Fit_A, Peak_Fit_B):

	#join OutPutA[0] and OutPutB[0] here.
	Peak_Fit_A[0].loc[:,"Element Lines"] = Peak_Fit_A[0]["Element"]+"_"+Peak_Fit_A[0]["Line"]
	Peak_Fit_B[0].loc[:,"Element Lines"] = Peak_Fit_B[0]["Element"]+"_"+Peak_Fit_B[0]["Line"]

	Table = Peak_Fit_A[0].merge(Peak_Fit_B[0], how = 'inner', on = "Element Lines", suffixes = ["_A", "_B"])
	#clear where width is pinned at the max  or min limit.
	Good_Peaks = Table.loc[((np.round(Table["Width (keV)_A"],3)!=Peak_Fit_A[2][1]) & (np.round(Table["Width (keV)_B"],3)!=Peak_Fit_B[2][1])),:] #get the peaks that didn't hit the max or min width limit
	
	#the area of diffraction free peaks should be the same regardless of the detector width
	Good_Peaks['Area_A'] = Good_Peaks['Intensity_A']*Good_Peaks['Width (keV)_A']*FWHM_to_Sigma*np.sqrt(2*np.pi)
	Good_Peaks['Area_B'] = Good_Peaks['Intensity_B']*Good_Peaks['Width (keV)_B']*FWHM_to_Sigma*np.sqrt(2*np.pi)
	Good_Peaks['Area_A_Error'] = Good_Peaks['Area_A'] * (Good_Peaks['Intensity Std_A']/Good_Peaks['Intensity_A'] + Good_Peaks['Width Std_A']/Good_Peaks['Width (keV)_A'])
	Good_Peaks['Area_B_Error'] = Good_Peaks['Area_B'] * (Good_Peaks['Intensity Std_B']/Good_Peaks['Intensity_B'] + Good_Peaks['Width Std_B']/Good_Peaks['Width (keV)_B'])

	#get rid of peaks where the area is outside error
	A_Error_Limit = 0.05

	Good_Fits = Good_Peaks[((Good_Peaks['Area_A']-Good_Peaks['Area_B']).abs() < (Good_Peaks['Area_A_Error'] + Good_Peaks['Area_B_Error'])) & (Good_Peaks['Area_A_Error'] < Good_Peaks['Area_A']) & (Good_Peaks['Area_B_Error'] < Good_Peaks['Area_B']) & ((Good_Peaks['Area_A']-Good_Peaks['Area_B']).abs() / Good_Peaks[['Area_A','Area_B']].min(axis = 1) < A_Error_Limit)]

	OutPutSpectraA = Peak_Fit_A[1].copy()
	OutPutSpectraB = Peak_Fit_B[1].copy()
	OutPutSpectraA.loc[:,"Element Lines"] = OutPutSpectraA["Element"]+"_"+OutPutSpectraA["Line"]
	OutPutSpectraB.loc[:,"Element Lines"] = OutPutSpectraB["Element"]+"_"+OutPutSpectraB["Line"]

	MatchingA = OutPutSpectraA[OutPutSpectraA["Element Lines"].isin(Good_Fits['Element Lines'])]
	MatchingB = OutPutSpectraB[OutPutSpectraB["Element Lines"].isin(Good_Fits['Element Lines'])]

	width_fit_A = MatchingA["Fit_Spectra"].copy()
	width_fit_B = MatchingB["Fit_Spectra"].copy()

	n_points = 4096
	n_fits = len(MatchingA)
	Width_Miss = np.zeros((n_fits,n_points))
	Width_Miss_True = np.zeros((n_fits,n_points))
	max_idx = np.zeros(n_fits)
	# plt.figure()
	for j in range(n_fits):
		max_index = np.argmax(np.abs((width_fit_A.iloc[j],width_fit_B.iloc[j])))
		if max_index < len(width_fit_A.iloc[j]):
			max_idx[j] = max_index
		else:
			max_idx[j] = max_index - len(width_fit_A.iloc[j])
		Width_Miss[j,:] = (width_fit_A.iloc[j]-width_fit_B.iloc[j])/np.max(np.abs(width_fit_A.iloc[j]-width_fit_B.iloc[j]))
		Width_Miss_True[j,:] = width_fit_A.iloc[j]-width_fit_B.iloc[j]
		
	width_miss = pd.DataFrame({"Element Lines":MatchingA["Element Lines"], "Max Idx": max_idx})
	width_miss["Width Miss"] = Width_Miss.tolist()

	return Width_Miss_True.sum(0), Good_Fits

def record_group_fit(group, pmc, idxs, popt, std, noise_vec, matchedfilter, eliminated_idx):
	fit_data = []
	
	Sigma_to_FWHM = 2 * np.sqrt(2 * np.log(2))
	new_idxs = [i for j, i in enumerate(idxs) if j not in eliminated_idx] #get rid of the elimiated indicies
	if len(new_idxs) != len(popt)/3:
		print('somethings up, not enough peaks: pmc: {}'.format(pmc))
	for k, idx in enumerate(new_idxs):
		A, mu, sigma = map(float, popt[3*k:3*(k+1)])
		d_A, d_mu, d_sigma = map(float, std[3*k:3*(k+1)])
		detector = "A" if A > 0 else "B"
		fwhm = sigma * Sigma_to_FWHM
		noise_at_peak = float(noise_vec[idx])
		MaxVal = float(matchedfilter[idx])

		fit_data.append({
			"pmc": pmc,
			"detector": detector,
			"E keV": mu,
			"E stdev keV": d_mu,
			"amplitude counts": A,
			"amplitude stdev counts": d_A,
			"FWHM keV": fwhm,
			"FWHM stdev keV": d_sigma * Sigma_to_FWHM,
			"noise threshold counts": noise_at_peak,
			"matched filter counts": MaxVal,
		})
	return fit_data

def fit_diffraction_peaks_combined(peak_idx, peak_sign, EA, EnergyA, diff_signed, width_difference, matched_filter, fit_records, NoiseFloor, pmc, poptA_Bulk_Widths, poptB_Bulk_Widths, ax1 = None, ax2 = None):

	per_channel = (EnergyA[1]-EnergyA[0])
	margin = 0.4  # keV

	plot_label = 'Multi-Gauss Fit'
	plot_colour = 'green'
	line_colour = 'tomato'
	fit_label = "positive"
	omitted_line_limits = [0, 50]

	idxs = peak_idx
	signs = peak_sign
	all_mu = [EnergyA[idx] for idx in idxs]
	min_mu, max_mu = min(all_mu), max(all_mu)
	fit_mask = (EA >= min_mu - margin) & (EA <= max_mu + margin)
	x1 = EA[fit_mask]
	y = np.asarray(diff_signed - width_difference, dtype=float)[fit_mask]

	p0 = []
	bounds_lower_initial = []
	bounds_upper_initial = []
	exp_fwhm_list = []
	sig_lo_list  = []
	sig_hi_list = []
	for idx, sgn in zip(idxs, signs):
		mu0 = EnergyA[idx]
		#Get bounds
		mu0_bound_lower = mu0-per_channel*6
		mu0_bound_upper = mu0+per_channel*6
		amp0 = matched_filter[idx]
		if amp0 == 0:
			amp0 = 1*sgn
		fwhm = fwhm_expected(mu0, poptA_Bulk_Widths, poptB_Bulk_Widths) # <-- need to redo the fwhm_expected to reflect the new method.
		sigma = fwhm * FWHM_to_Sigma
		sig_lo, sig_hi = sigma-1e-9, sigma+1e-9#sigma_bounds_for(sigma)
		
		
		amp_low = np.min((0, 4*amp0))
		amp_high = np.max((0, 4*amp0))
		bounds_lower_initial += [amp_low, mu0_bound_lower, sig_lo]
		bounds_upper_initial += [amp_high, mu0_bound_upper, sig_hi]
	
		sigma_middle = np.average((sig_lo, sig_hi)) #when sigma_bounds_for has a min greater than expected then need to make the curve fit work.
		p0 += [amp0, mu0, sigma_middle]
	
	delta_E = fwhm/2

	bounds_lower = np.min((bounds_lower_initial,bounds_upper_initial),axis=0)
	bounds_upper = np.max((bounds_lower_initial,bounds_upper_initial),axis=0)

	popt, pcov = curve_fit(multi_gauss, x1, y, p0=p0, bounds=(bounds_lower, bounds_upper))

	std = np.sqrt(np.diag(pcov))
	popt_new = []
	std_new = []
	eliminatedA = [] # for plotting
	eliminated_idx = []
	Fitted_Energies = popt[1::3]
	Fitted_Amplitudes = popt[0::3]

	pos_fitted_peaks = np.where(Fitted_Amplitudes > 0)[0]
	neg_fitted_peaks = np.where(Fitted_Amplitudes < 0)[0]

	if len(pos_fitted_peaks) > 0:

		for w in pos_fitted_peaks:
			energy_idx = np.argmin(np.abs(EnergyA - Fitted_Energies[w]))

			if Fitted_Energies[w] <1.8:
				eliminatedA.append(Fitted_Energies[w])
				eliminated_idx.append(w)

			elif np.abs(Fitted_Amplitudes[w]) < np.abs(NoiseFloor[energy_idx]):
			
				eliminatedA.append(Fitted_Energies[w])
				eliminated_idx.append(w)

			else:
				popt_new.extend(popt[3*w:3*(w+1)])
				std_new.extend(std[3*w:3*(w+1)])

	if len(neg_fitted_peaks) >0:

		for w in neg_fitted_peaks:
			energy_idx = np.argmin(np.abs(EnergyA - Fitted_Energies[w]))

			if Fitted_Energies[w] < 1.8:
				eliminatedA.append(Fitted_Energies[w])
				eliminated_idx.append(w)
			elif np.abs(Fitted_Amplitudes[w]) < np.abs(NoiseFloor[energy_idx]):
			
				eliminatedA.append(Fitted_Energies[w])
				eliminated_idx.append(w)

			else:
				popt_new.extend(popt[3*w:3*(w+1)])
				std_new.extend(std[3*w:3*(w+1)])

	fit_records.append(record_group_fit(fit_label, pmc, idxs, popt_new, std_new, NoiseFloor, matched_filter,eliminated_idx))
	
	fit_array = np.reshape(popt_new, (-1,3))

	popt_pos = fit_array[fit_array[:,0]>0,:].reshape(-1)
	popt_neg = fit_array[fit_array[:,0]<0,:].reshape(-1)

	if ax1 is not None:
		ax1.vlines(eliminatedA, np.abs(omitted_line_limits[0]), np.abs(omitted_line_limits[1]), colors = line_colour, lw = 0.8, ls = '-.', label = 'omitted peaks - low intensity')
		ax2.vlines(eliminatedA, omitted_line_limits[0], omitted_line_limits[1], colors = line_colour, lw = 0.8, ls = '-.', label = 'omitted peaks - low intensity')
		if len(popt_pos)>0:
			ax1.plot(EA, np.abs(multi_gauss(EA, *popt_pos)), color='tomato', lw=1, label=plot_label)
			ax2.plot(EA, multi_gauss(EA, *popt_pos), color='tomato', lw=1, label=plot_label)
		if len(popt_neg)>0:
			ax1.plot(EA, np.abs(multi_gauss(EA, *popt_neg)), color='slategray', lw=1, label=plot_label)
			ax2.plot(EA, multi_gauss(EA, *popt_neg), color='slategray', lw=1, label=plot_label)
		return [fit_records, ax1, ax2]
	else:
		return [fit_records]

def find_diffraction_peaks_combined(peak_sign, peak_idx, matched_filter, EA, EnergyA, diff_signed, peak_accumulator, pmc, poptA_Bulk_Widths, poptB_Bulk_Widths):

	idxs = peak_idx
	signs = peak_sign
	all_mu = [EnergyA[idx] for idx in idxs]
	min_mu, max_mu = min(all_mu), max(all_mu)
	margin = 0.4  # keV
	fit_mask = (EA >= min_mu - margin) & (EA <= max_mu + margin)
	x1 = EA[fit_mask]
	y = np.asarray(diff_signed, dtype=float)[fit_mask]
	# y = diff_signed

	peak_centres = []
	peak_amplitudes = []

	for idx, sgn in zip(idxs, signs):
		mu0 = EnergyA[idx]
		#Get bounds
		mu0_bound_lower = mu0-0.001 #give this a tight fit range of 5eV for the finding routine
		mu0_bound_upper = mu0+0.001
		amp0 = matched_filter[idx]
		if amp0 == 0:
			amp0 = 1*sgn
		fwhm = fwhm_expected(mu0, poptA_Bulk_Widths, poptB_Bulk_Widths)

		sigma = fwhm * FWHM_to_Sigma
		sig_lo, sig_hi = sigma - 1e-9, sigma + 1e-9
		
		
		amp_low = np.min((0, 4*amp0))
		amp_high = np.max((0, 4*amp0))
		bounds_lower_initial = [amp_low, mu0_bound_lower, sig_lo]
		bounds_upper_initial = [amp_high, mu0_bound_upper, sig_hi]
		#make sure bounds are set correctly
		bounds_lower = np.min((bounds_lower_initial,bounds_upper_initial),axis=0)
		bounds_upper = np.max((bounds_lower_initial,bounds_upper_initial),axis=0)
		sigma_middle = np.average((sig_lo, sig_hi)) #when sigma_bounds_for has a min greater than expected then need to make the curve fit work.
		p0 = [amp0, mu0, sigma_middle]
		try:
			popt, _ = curve_fit(gauss_function, x1, y, p0=p0, bounds=(bounds_lower, bounds_upper))
			peak_accumulator[fit_mask] += gauss_function(x1, *popt)

			peak_centres.append(np.argmin(np.abs(EnergyA - popt[1])))
			peak_amplitudes.append(popt[0])

		except RuntimeError:
			print("Multi-peak fit failed")
		except ValueError:
			print("errored out of the fits at pmc {}\nlower bounds = {}\np0 = {}\nupper bounds = {}".format(pmc, bounds_lower , p0, bounds_upper))


	return [peak_centres, peak_accumulator,  np.sign(peak_amplitudes)]

#Exclude anything within n FWHM of existing peaks 
def _mask_far_from_firstpass(cands, idx, FWHM_channels, n=1):
	if len(cands) == 0:
		return np.array([], dtype=bool)
	if len(idx) == 0:
		return np.ones_like(cands, dtype=bool)
	return np.all((np.abs(cands[:,None] - idx) > (n *FWHM_channels)), axis=1)

def find_PIXL_diffraction_combined(EnergyA, diff_signed, pmc, NoiseFloor, width_difference, poptA_Bulk_Widths, poptB_Bulk_Widths, plot_flag = 0):
	###
	#Input is energy calibrated, intensity offset corrected spectra
	#noise_single in the sqrt of the average of the whole scan (or subset of the scan)
	###
	
	#Minimum multiplier used when detecting second pass peaks - Ensures additional peaks are not identified with no significant change compared to noise
	SNR_MIN = 1.2

	peak_idx=[]
	
	#Array to collect peak fitting information for review
	fit_records = []
	
	#Guassian and FWHM data
	FWHM_to_Sigma = 1.0 / (2 * np.sqrt(2 * np.log(2)))
	
	
	#Detector resolution (in keV)
	FWHM_detector = sqrt_fit(6, *np.min((poptA_Bulk_Widths, poptB_Bulk_Widths), axis = 0))# WidthEstimate #get this from the bulk width fits.
	Sigma_detector = FWHM_detector * FWHM_to_Sigma
	
	EA = np.asarray(EnergyA, dtype=float)

	low_energy_cut_idx = np.argmin(np.abs(EA-1.5)) #below 1.5keV we can't get diffraction - no incident beam


	#Convert width from keV to “channels”
	channel_width_keV = float(EnergyA[1] - EnergyA[0]) #channel with also equals gain.
	
	FWHM_channels = FWHM_detector/channel_width_keV 
	

	if plot_flag != 0:
		fig, (ax1,ax2) = plt.subplots(2)
		fig.set_size_inches(10, 7)
	
	#Accumulate first-pass fitted model (A–B domain) - Used for establishing first pass to then compute data to be used in second pass
	peak_accumulator = np.zeros_like(EA, dtype=float)
	n_pass_centers_idx = []  #Channel indices of n-th-pass peak seeds
	
	peak_centres = [] #fitted peak centres
	peak_signs = [] #fitted peak signs -- needed for setting amplitidue direction p0 value
	pass_number = []

	
	if not isinstance(diff_signed, np.ndarray):
		diff_signed = np.asarray(diff_signed, dtype=float)

	matched_filter = matched_gaussian_filter(diff_signed, float(EnergyA[1] - EnergyA[0]), FWHM_detector/2)
	matched_filter_original = matched_filter.copy()
	matched_filter_width_corrected_original = matched_filter - width_difference
	diff_signed_original = diff_signed.copy()
	#####

	n_passes = 2
	for p in range(n_passes):
		
		matched_filter = matched_gaussian_filter(diff_signed - peak_accumulator, float(EnergyA[1] - EnergyA[0]), FWHM_detector/2)
		matched_filter_width_corrected = matched_filter - width_difference
		#Finding peak candidates
		cand_idx = np.where((np.abs(matched_filter_width_corrected) >  NoiseFloor) & (np.abs(matched_filter) >  NoiseFloor) & (np.abs(matched_filter_width_corrected) > 1) )[0]
		#only keep cand_idx above the low energy cut
		cand_idx = cand_idx[cand_idx > low_energy_cut_idx]
		# #Require seed SNR before any second-pass fitting - Ensuring change beyond noise floor is meaningful
		if p > 0:
			seed_snr = np.abs(matched_filter_width_corrected[cand_idx]) / np.maximum(NoiseFloor[cand_idx], 1e-12)
			cand_idx = cand_idx[seed_snr >= SNR_MIN]

		#Making NAN array
		Pos = np.full_like(matched_filter, np.nan, dtype=float)
		Neg = np.full_like(matched_filter, np.nan, dtype=float)

		#Candidates for pos and neg
		Pos[cand_idx] = matched_filter_width_corrected[cand_idx] * (matched_filter_width_corrected[cand_idx] > 0)
		Neg[cand_idx] = matched_filter_width_corrected[cand_idx] * (matched_filter_width_corrected[cand_idx] < 0)

		# Pos[cand_idx] = matched_filter[cand_idx] * (matched_filter[cand_idx] > 0)
		# Neg[cand_idx] = matched_filter[cand_idx] * (matched_filter[cand_idx] < 0)

		#Getting the indices of the peaks for first pass
		#Find local maxima in pos mask
		Pos_peaks1 = np.where(np.diff(np.sign(np.diff(Pos))) == -2)[0] + 1
		#Find local maxima in neg mask
		Neg_peaks1 = np.where(np.diff(np.sign(np.diff(Neg))) ==  2)[0] + 1


		
		PosMaskNew = _mask_far_from_firstpass(Pos_peaks1, n_pass_centers_idx, FWHM_channels, 0.75)
		NegMaskNew = _mask_far_from_firstpass(Neg_peaks1, n_pass_centers_idx, FWHM_channels, 0.75)
		
		Pos_peaks=Pos_peaks1[PosMaskNew]
		Neg_peaks=Neg_peaks1[NegMaskNew]

		peak_idx  = (np.concatenate([np.unique(Pos_peaks), np.unique(Neg_peaks)]).astype(int)
					  if (len(Pos_peaks)+len(Neg_peaks)) else np.array([], int))
		peak_sign = (np.sign(matched_filter[peak_idx]) if len(peak_idx) else np.array([], int))

		

		n_pass_centers_idx = peak_idx.copy()

		if len(peak_idx) > 0:
			peak_fits = find_diffraction_peaks_combined(peak_sign, peak_idx, matched_filter_width_corrected, EA, EnergyA, diff_signed, peak_accumulator, pmc, poptA_Bulk_Widths, poptB_Bulk_Widths)
			peak_accumulator = peak_fits[1]
			peak_centres.extend(peak_fits[0])
			peak_signs.extend(peak_fits[2])
			pass_number.extend(np.ones(len(peak_fits[2]))*p)


	if len(peak_centres) > 0:

		if plot_flag != 0:
			peak_fit_output = fit_diffraction_peaks_combined(peak_centres, peak_signs, EA, EnergyA, diff_signed_original, width_difference, matched_filter_width_corrected_original , fit_records, NoiseFloor, pmc, poptA_Bulk_Widths, poptB_Bulk_Widths, ax1, ax2)
		else:
			peak_fit_output = fit_diffraction_peaks_combined(peak_centres, peak_signs, EA, EnergyA, diff_signed_original, width_difference, matched_filter_width_corrected_original , fit_records, NoiseFloor, pmc, poptA_Bulk_Widths, poptB_Bulk_Widths)

		if  peak_fit_output is not None:
			if len(peak_fit_output) == 2:
				peak_accumulator = peak_fit_output[0]
				fit_records = peak_fit_output[1]
			elif len(peak_fit_output) == 4:
				peak_accumulator = peak_fit_output[0]
				fit_records = peak_fit_output[1]
				ax1 = peak_fit_output[2]
				ax2 = peak_fit_output[3]
		
	if plot_flag != 0:
		return fit_records, ax1, ax2
	else:
		return fit_records

#intensity ratio
def intenstiy_ratio(OutPutA, OutPutB): 

	from sklearn.linear_model import RANSACRegressor, LinearRegression

	Error_Limit_I = 0.1
	Error_Limit_W = 0.1
	Error_Limit_A = 0.1
	
	TableA = OutPutA[0]
	TableB = OutPutB[0]

	TableA['Intensity sqrt'] = np.sqrt(TableA["Intensity"])
	TableB['Intensity sqrt'] = np.sqrt(TableB["Intensity"])

	# FeA_ab_ratio = TableA[(TableA['Element']=='Fe') & (TableA['Line']=='Ka')]['Intensity'].values / TableA[(TableA['Element']=='Fe') & (TableA['Line']=='Kb')]['Intensity'].values
	# FeB_ab_ratio = TableB[(TableB['Element']=='Fe') & (TableB['Line']=='Ka')]['Intensity'].values / TableB[(TableB['Element']=='Fe') & (TableB['Line']=='Kb')]['Intensity'].values

	TableA['Area'] = TableA['Intensity']*TableA['Width (keV)']*FWHM_to_Sigma*np.sqrt(2*np.pi)
	TableB['Area'] = TableB['Intensity']*TableB['Width (keV)']*FWHM_to_Sigma*np.sqrt(2*np.pi)
	TableA['Area_Error'] = TableA['Area'] * (TableA['Intensity Std']/TableA['Intensity'] + TableA['Width Std']/TableA['Width (keV)'])
	TableB['Area_Error'] = TableB['Area'] * (TableB['Intensity Std']/TableB['Intensity'] + TableB['Width Std']/TableB['Width (keV)'])
	

	#can I be even less restrictive here? -- redo this as area error rather than intensity and width error
	# Good_A = TableA[((TableA["Intensity Std"].values/TableA["Intensity"].values <= Error_Limit_I) & (TableA["Width Std"].values/TableA["Width (keV)"].values <= Error_Limit_W))]
	# Good_B = TableB[((TableB["Intensity Std"].values/TableB["Intensity"].values <= Error_Limit_I) & (TableB["Width Std"].values/TableB["Width (keV)"].values <= Error_Limit_W))]
	Good_A = TableA[TableA["Area_Error"].values/TableA["Area"].values <= Error_Limit_A]
	Good_B = TableB[TableB["Area_Error"].values/TableB["Area"].values <= Error_Limit_A]
	
	Good_Peaks_All = pd.merge(Good_A,Good_B, on = ["Element", "Line"], suffixes = ["_A", "_B"])

	Good_Keepers = Good_Peaks_All[Good_Peaks_All['Element'].isin(['Si'])]

	#get rid of widths that are too wide or narrow (over 2 stdev away from the trend)
	ransac1 = RANSACRegressor(estimator=LinearRegression(), residual_threshold = Good_Peaks_All[['Width (keV)_A','Width (keV)_B']].values.std()*3)
	regA = ransac1.fit(Good_Peaks_All['Energy (keV)_A'].values.reshape(-1, 1), Good_Peaks_All['Width (keV)_A'].values.reshape(-1, 1))
	regB = ransac1.fit(Good_Peaks_All['Energy (keV)_B'].values.reshape(-1, 1), Good_Peaks_All['Width (keV)_B'].values.reshape(-1, 1))

	inside_A = regA.inlier_mask_
	inside_B = regA.inlier_mask_
	
	Good_Peaks = Good_Peaks_All[np.logical_and(inside_A, inside_B)]

	#get rid of peaks where the energy shifted fit is greater than one channel (~ 8eV)
	Good_E = Good_Peaks[np.abs(Good_Peaks['Energy Shift_A']-Good_Peaks['Energy Shift_B'])<0.008]
	#get rid of peaks where the width is not within 10% of the narrowest (keep Mg)
	
	Good = Good_E#[(((Good_E["Width (keV)_A"] - Good_E["Width (keV)_B"])/Good_E[["Width (keV)_A","Width (keV)_B"]].min(axis = 1)).abs() < 0.1)]

	#only keep one line per elements
	Good = Good.sort_values(by = 'Area_A', ascending = False).drop_duplicates(subset = ['Element'], keep = 'first')

	#just get n elements above and below Z = 21 (Ca is Low, Ti is high) 
	z_lim = 21
	n = 3
 
	LowE_Elements = []
	HighE_Elements = []
	for i in range(len(Good)):
		if xraydb.atomic_number(Good['Element'].iloc[i]) < z_lim:
			LowE_Elements.append(Good.iloc[i].values)
		else:
			HighE_Elements.append(Good.iloc[i].values)

	HighE_Elements = pd.DataFrame(HighE_Elements,columns=Good.columns)
	LowE_Elements = pd.DataFrame(LowE_Elements,columns=Good.columns)
	if len(HighE_Elements)>0:
		HighE_Elements_maxI = HighE_Elements.loc[HighE_Elements[["Area_A","Area_B"]].mean(axis=1).nlargest(n).index]
	else:
		HighE_Elements_maxI = HighE_Elements
	if len(LowE_Elements)>0:
		LowE_Elements_maxI = LowE_Elements.loc[LowE_Elements[["Area_A","Area_B"]].mean(axis=1).nlargest(n).index]
	else:
		LowE_Elements_maxI = LowE_Elements
	
	if len(LowE_Elements_maxI)==0:
		Good = HighE_Elements_maxI
	elif len(HighE_Elements_maxI)==0:
		Good = LowE_Elements_maxI
	else:
		Good = pd.concat([LowE_Elements_maxI,HighE_Elements_maxI], ignore_index = True)


	if not (any(Good['Element'].str.contains("Si"))):
		Good = pd.concat([Good_Keepers, Good], ignore_index=True)

	Good.sort_values(by = 'Area_A', ascending = False, inplace = True)

	Good['Ratio'] = Good["Area_A"]/Good["Area_B"]

	Good['Ratio Error'] = np.sqrt((Good["Area_Error_A"]/Good["Area_A"])**2 + (Good["Area_Error_B"]/Good["Area_B"])**2)

	Good_Ratios = Good

	if len(Good_Ratios)>=2:

		popt_L, pcov = curve_fit(line, Good_Ratios["Energy (keV)_A"], Good_Ratios['Ratio'], sigma = Good_Ratios['Ratio Error'], p0 = [0, 1], bounds = ([-0.03, 0.1],[0.03, 10] )) #Use absolute rather than relitive errors so Fe Ka ins't weighted too much

		return popt_L#, Good_Ratios['Ratio'], Good_Ratios["Energy (keV)_A"], Good_Ratios['Ratio Error'], Bad_Ratios["Energy (keV)_A"], Bad_Ratios['Ratio'], Bad_Ratios['Ratio Error'], Good

	else:
		return [0]

#-----------------------------------------------------------#
#functions finished, on to the process
#-----------------------------------------------------------#

#make the read data a function with a standard output.
def read_PIXL_spectra_data(Data, groups = 1):

	#get the index of the relevant data based on the first column header values
	CalData=Data.index[Data[0]=='SCLK_A'].tolist()[0] #columns 7, 8, 9 and 10 contain A, B per channel and A, B offset needed for cal
	PMCData=Data.index[Data[0]=='PMC'].tolist()[0]
	DetAData=Data.index[Data[0]=='A_1'].tolist()[0]
	DetBData=Data.index[Data[0]=='B_1'].tolist()[0]
	PMCs=Data.iloc[PMCData+1:DetAData,0].astype(int).to_numpy()

	if len(np.unique(groups))==1: #if no groups are supplied then they're all the 0th group
		df_groups = pd.DataFrame({'PMC':PMCs,'noise group':0})
	else:
		df_groups = pd.DataFrame({'PMC':PMCs,'noise group':groups})

	#get the cal data - doesn't rely on indexing, expandable to one per PMC
	CalHeadings=Data.iloc[CalData,:]
	GainA=CalHeadings[CalHeadings == 'XPERCHAN_A'].index[0]
	GainB=CalHeadings[CalHeadings == 'XPERCHAN_B'].index[0]

	OffsetA=CalHeadings[CalHeadings == 'OFFSET_A'].index[0]
	OffsetB=CalHeadings[CalHeadings == 'OFFSET_B'].index[0]

	CalA=Data.iloc[CalData+1:PMCData,[GainA,OffsetA]].astype('float').rename(columns={GainA: "Gain A", OffsetA: "Offset A"}).set_index(PMCs)
	CalB=Data.iloc[CalData+1:PMCData,[GainB,OffsetB]].astype('float').rename(columns={GainB: "Gain B", OffsetB: "Offset B"}).set_index(PMCs)

	RawDetA=Data.iloc[DetAData+1:DetBData,:].astype(float).set_index(PMCs)
	RawDetA.index.names = ['PMC']
	RawDetB=Data.iloc[DetBData+1:,:].astype(float).set_index(PMCs)
	RawDetB.index.names = ['PMC']

	Energy=np.linspace(0,Data.shape[1],Data.shape[1])

	nClusters = len(np.unique(groups))
	NoiseLevel=np.zeros((nClusters,len(Energy)))

	#calculate the sqrt(N) noise level for each cluster
	for i in range(nClusters):
		DetAMean=pd.merge(RawDetA,df_groups[df_groups['noise group']==i]['PMC'], on='PMC').mean(axis=0)
		DetBMean=pd.merge(RawDetB[1:],df_groups[df_groups['noise group']==i]['PMC'], on='PMC').mean(axis=0)
		NoiseLevel[i,:]=2*np.sqrt(np.minimum(DetAMean[1:],DetBMean[1:]))
	
	return PMCs, CalA, CalB, Energy, RawDetA, RawDetB, NoiseLevel, df_groups

def read_simulation_data(base_dir):
	RawDetA = pd.read_csv(glob.glob(os.path.join(base_dir,'*poisson_noise_width_detA.csv'))[0])
	RawDetA.index.names = ['PMC']
	RawDetB = pd.read_csv(glob.glob(os.path.join(base_dir,'*poisson_noise_width_detB.csv'))[0])
	RawDetB.index.names = ['PMC']

	nSpectra = len(RawDetA)

	CalData = pd.read_csv(glob.glob(os.path.join(base_dir,'*cal_data.csv'))[0])
	CalA = CalData[['Gain A','Offset A']].loc[CalData.index.repeat(nSpectra)].reset_index(drop=True)
	CalA['Gain A'] = CalA['Gain A'] * 1000
	CalB = CalData[['Gain B','Offset B']].loc[CalData.index.repeat(nSpectra)].reset_index(drop=True)
	CalB['Gain B'] = CalB['Gain B'] * 1000

	Energy=np.linspace(0,RawDetA.shape[1],RawDetA.shape[1])

	PMCs = np.arange(nSpectra) #PMCs in simulated data are just a sequential list

	#only one group for simuation data
	df_groups = pd.DataFrame({'PMC':PMCs,'noise group':0})

	DetAMean=RawDetA.mean(axis=0)
	DetBMean=RawDetB.mean(axis=0)
	NoiseLevel=2*np.sqrt(np.minimum(DetAMean,DetBMean))

	return PMCs, CalA, CalB, Energy, RawDetA, RawDetB, NoiseLevel, df_groups


if input_data == 'PIXL':
#get some elemental data to cluster the data based on elemental compositions for the noise floor.
	try:
		ElementData = glob.glob(os.path.join(base_dir,"*-All Points-expression-values.csv"))[0]
		Elem=pd.read_csv(ElementData)
		print('loaded PIXLISE elemental data')
		if len(Elem) > 100:
			unique_counts=np.array((0,0))
			nClusters=10
			Elem=Elem[['SiO2-best (wt%)','SO3-best (wt%)', 'CaO-best (wt%)','MnO-best (wt%)', 'FeO-best (wt%)']]
			while any(unique_counts < 50):
				nClusters=nClusters-1
				kmeans = KMeans(n_clusters=nClusters, random_state=0, copy_x=False)
				kmeans.fit(Elem)
				groups=kmeans.labels_
				_ , unique_counts = np.unique(groups,return_counts=True)
		else:
			print('not enough data to make noise threshold groups; only one noise threshold will be made')
			groups = [0]
			nClusters = 1
	except(ValueError, IndexError):
		print('PIXLISE data format not found, looking for pds data format file')
		ElementData = glob.glob(os.path.join(base_dir,'*rqc*'))[0]
		Elem=pd.read_csv(ElementData)
		print('loaded pds elemental data')
		if len(Elem) > 100:
			unique_counts=np.array((0,0))
			nClusters=10
			Elem=Elem[['SiO2_wt%','SO3_wt%', 'CaO_wt%','MnO_wt%', 'FeO-T_wt%']]
			while any(unique_counts < 50):
				nClusters=nClusters-1
				kmeans = KMeans(n_clusters=nClusters, random_state=0, copy_x=False)
				kmeans.fit(Elem)
				groups=kmeans.labels_
				_ , unique_counts = np.unique(groups,return_counts=True)
		else:
			print('not enough data to make noise threshold groups; only one noise threshold will be made')
			groups = [0]
			nClusters = 1

	except:
		print('Could not load chemical data; only one noise threshold will be made')
		groups = 0
		nClusters = 1
	print('grouped the data into {} cluster(s)'.format(int(nClusters)))
else:
	print('no oxide data for simulations, continuing with 1 cluster')
	groups = 0
	nClusters = 1


#read the data, depending on the type
if input_data == 'PIXL':
	try:
		RawData=glob.glob(os.path.join(base_dir,"*raw-spectra-All Points-Normal.csv"))[0]
		Data=pd.read_csv(RawData, names=list(range(4096)),dtype=object)
		PMCs, CalA, CalB, Energy, RawDetA, RawDetB, NoiseLevel, df_groups = read_PIXL_spectra_data(Data, groups)				
		p = Path(RawData)
		scan_name = p.parent.name or p.stem
		print('loaded {} spectra data'.format(scan_name))
	except(ValueError, IndexError):
		print('PIXLISE format spectra not found, trying pds format')
		RawData=glob.glob(os.path.join(base_dir,"*000rfs*.csv"))[0]
		Data=pd.read_csv(RawData, names=list(range(4096)),dtype=object)
		PMCs, CalA, CalB, Energy, RawDetA, RawDetB, NoiseLevel, df_groups = read_PIXL_spectra_data(Data, groups)			
		p = Path(RawData)
		scan_name = p.parent.name or p.stem
		print('loaded {} spectra data'.format(scan_name))
	except:
		print('Could not load any spectra data')
		sys.exit(1)

if input_data == 'simulation':
	try:
		PMCs, CalA, CalB, Energy, RawDetA, RawDetB, NoiseLevel, df_groups = read_simulation_data(base_dir)			
		scan_name = os.path.split(base_dir)[-1]
		print('loaded {} spectra data'.format(scan_name))
	except:
		print('Could not load {}'.format(base_dir))
		sys.exit(1)


#get the bulk widths as a seed
DetABulkMean = RawDetA.mean(axis=0)
DetBBulkMean = RawDetB.mean(axis=0)

EnergyAMean = ((Energy*CalA.mean().iloc[0])+CalA.mean().iloc[1])/1000
EnergyBMean = ((Energy*CalB.mean().iloc[0])+CalB.mean().iloc[1])/1000

#get some bulk data for peak width seeds.
Seed_Widths = [0, 0.16]
Low_Width = 0.5
High_Width = 2.0

#get the background to subtract for the bulk
baseline_fitterA = Baseline(x_data=EnergyAMean)
backA = baseline_fitterA.snip(DetABulkMean.to_numpy())

baseline_fitterB = Baseline(x_data=EnergyBMean)
backB = baseline_fitterB.snip(DetBBulkMean.to_numpy())

BulkOutPutA = peak_fitting(EnergyAMean,DetABulkMean.to_numpy()-backA[0], 0.05) #mean energy and data, allow energy to shift by 50eV
GoodBulkA = BulkOutPutA[0][((np.round(BulkOutPutA[0]["Width (keV)"],3)<Seed_Widths[1]*High_Width) & (np.round(BulkOutPutA[0]["Width (keV)"],3)>Seed_Widths[1]*Low_Width))] #get the peaks that didn't hit the max or min width limit
GoodBulkA['ElementLine']=GoodBulkA['Element']+'_'+GoodBulkA['Line']

BulkOutPutB = peak_fitting(EnergyBMean,DetBBulkMean.to_numpy()-backA[0], 0.05) #mean energy and data, allow energy to shift by 50eV
GoodBulkB = BulkOutPutB[0][((np.round(BulkOutPutB[0]["Width (keV)"],3)<Seed_Widths[1]*High_Width) & (np.round(BulkOutPutB[0]["Width (keV)"],3)>Seed_Widths[1]*Low_Width))] #get the peaks that didn't hit the max or min width limit
GoodBulkB['ElementLine']=GoodBulkB['Element']+'_'+GoodBulkB['Line']

Good_All=pd.merge(GoodBulkA,GoodBulkB,on = 'ElementLine')
#only keep Ka peaks
Good = Good_All[Good_All['Line_x']=='Ka']

# #get the n most intense lines to calculate the widths on
nElements = 3
if len(Good)>nElements:
	Good = Good.sort_values(by = "Intensity_x")[-nElements:]
poptA_Bulk_Widths, pcovA_Bulk_Widths = curve_fit(sqrt_fit, Good["Energy (keV)_x"], Good["Width (keV)_x"], sigma = Good["Width Std_x"])
poptB_Bulk_Widths, pcovB_Bulk_Widths = curve_fit(sqrt_fit, Good["Energy (keV)_y"], Good["Width (keV)_y"], sigma = Good["Width Std_y"])

#get some bounds for the individual widths
widthA_bounds_lower = [poptA_Bulk_Widths[0]*0.9, poptA_Bulk_Widths[1]*0.9]
widthA_bounds_upper = [poptA_Bulk_Widths[0]*1.1, poptA_Bulk_Widths[1]*1.1]
widthB_bounds_lower = [poptA_Bulk_Widths[0]*0.9, poptA_Bulk_Widths[1]*0.9]
widthB_bounds_upper = [poptA_Bulk_Widths[0]*1.1, poptA_Bulk_Widths[1]*1.1]

#set up a DataFrame to store the fitted peak data
#Columns expected by fit record group
BASE_COLS = ["pmc", 
			"detector",
			"E keV",
			"E stdev keV",
			"amplitude counts",
			"amplitude stdev counts",
			"FWHM keV",
			"FWHM stdev keV",
			"noise threshold counts",
			"matched filter counts",
			]

DiffractionFitsAuto = pd.DataFrame(columns=BASE_COLS)

for i in range(1):#len(PMCs)):

	#get the PMC
	pmc=PMCs[i]

	Group = df_groups.iloc[i,-1]
	try:
		NoiseFloor = NoiseLevel[Group,:]
	except(KeyError):
		NoiseFloor = NoiseLevel.to_numpy()

	#get the raw spectra data
	DetASpectra = RawDetA.iloc[i]
	DetBSpectra = RawDetB.iloc[i]
	
	EnergyA = ((Energy*CalA['Gain A'].iloc[i])+CalA['Offset A'].iloc[i])/1000
	EnergyB = ((Energy*CalB['Gain B'].iloc[i])+CalB['Offset B'].iloc[i])/1000

	#interpolate the det B spectra to the Det A energy
	DetBdatainterp = np.interp(EnergyA, EnergyB, DetBSpectra)


	#get the intensity normalisation for PIXL data - not required for simulation or well prepared samples
	if intensity_correction == 'yes':
		#get some peak heights to normalise the spectral intensity
		NormalisationA = peak_fitting(EnergyA, DetASpectra, 0.03)
		NormalisationB = peak_fitting(EnergyB, DetBSpectra, 0.03)
		intensity_fit = intenstiy_ratio(NormalisationA, NormalisationB) # <-- update this to only have the one output

		if len(intensity_fit) == 1: #this means the spectra cannot be normalised and so we skip it, indicated by zeros in the output
			print("can't normalise pmc {}, skipping".format(pmc))
			fit_data =  [{'pmc': pmc,
						'detector': 'X',
						'E keV': 0,
						'E stdev keV': 0,
						'amplitude counts': 0,
						'amplitude stdev counts': 0,
						'FWHM keV': 0,
						'FWHM stdev keV': 0,
						'noise threshold counts': 0,
						'matched filter counts': 0}]
			DiffractionFitsAuto=pd.concat([DiffractionFitsAuto,pd.DataFrame(fit_data)], ignore_index=True)		
			continue

	else: #no intensity correction.
		intensity_fit = [0, 1] # a flat line at y = 1

	IntensityFitLine = line(EnergyA, *intensity_fit)
	DetBNormSpectra = DetBdatainterp*IntensityFitLine
	if not isinstance(DetBNormSpectra, np.ndarray):
		DetBNormSpectra = DetBNormSpectra.to_numpy()

	#fit some peaks for fitting the peak widths to a sqrt function and calculating the width_difference function
	#get the background to subtract for the individual spectra
	baseline_fitterA = Baseline(x_data=EnergyA)
	backA = baseline_fitterA.snip(DetASpectra.to_numpy())
	baseline_fitterB = Baseline(x_data=EnergyB)
	backB = baseline_fitterB.snip(DetBNormSpectra)
	Peak_Fit_A = peak_fitting(EnergyA, DetASpectra-backA[0], 0.03)
	Peak_Fit_B = peak_fitting(EnergyB, DetBNormSpectra-backB[0], 0.03)

	#get the difference between fitted peaks to find where detector width differences and small calibration errors result in false peaks in diff_signed
	width_difference, good_fits = width_mismatch(Peak_Fit_A, Peak_Fit_B)

	try:
		poptA_Widths, _ = curve_fit(sqrt_fit, good_fits["Energy (keV)_A"], good_fits["Width (keV)_A"], sigma = good_fits["Width Std_A"], p0=poptA_Bulk_Widths, bounds=(widthA_bounds_lower, widthA_bounds_upper))
		poptB_Widths, _ = curve_fit(sqrt_fit, good_fits["Energy (keV)_B"], good_fits["Width (keV)_B"], sigma = good_fits["Width Std_B"], p0=poptB_Bulk_Widths, bounds=(widthB_bounds_lower, widthB_bounds_upper))
	except:
		print("widths for pmc {} can't be estimated, reverting to bult width estimate".format(pmc))
		poptA_Widths = poptA_Bulk_Widths.copy()
		poptB_Widths = poptB_Bulk_Widths.copy()

	#get the A - B difference (calibrated in energy and intensity)
	diff_signed = DetASpectra - DetBNormSpectra

	#get the initial matched filter
	matched_filter = matched_gaussian_filter(diff_signed, float(EnergyA[1] - EnergyA[0])) - width_difference
	matched_filter_og = matched_gaussian_filter(diff_signed, float(EnergyA[1] - EnergyA[0]))
	#get the A - B difference (calibrated in energy)
	diff_signed_no_norm = DetASpectra - DetBSpectra

	#get the initial matched filter
	matched_filter_no_norm = matched_gaussian_filter(diff_signed_no_norm, float(EnergyA[1] - EnergyA[0]))

	if plot_flag != 0: #all except 0 need the plot to be made
		fit_records, ax1, ax2 = find_PIXL_diffraction_combined(EnergyA, diff_signed, pmc, NoiseFloor, width_difference, poptA_Widths, poptB_Widths, plot_flag)
		
		ax3 = ax1.twinx()
		ax3.plot(EnergyA,DetASpectra, 'r',lw = 0.5, label = "Det A")
		ax3.plot(EnergyB, DetBSpectra,'k',lw = 0.5, ls = ':', label = "Det B - pre normalisation")
		ax3.plot(EnergyA, DetBNormSpectra,'k',lw = 0.5,label = "Det B - post normalisation")
		ax1.set_title("{}; PMC: {}".format(scan_name,pmc))
		ax1.set_ylabel("diffraction counts")
		ax3.set_yscale('log')
		ax3.set_xlim(0,15)
		ax3.set_ylim(0.1,np.max(DetASpectra)*1.5)
		ax3.set_ylabel("counts")

		ax2.hlines(0, np.min(EnergyA), np.max(EnergyA), colors = 'k', lw = 0.5, label = 'zero line', zorder=0)
		ax2.plot(EnergyA, -NoiseFloor, c = 'orange', lw = 0.8, label = 'noise floor', zorder=0)
		ax2.plot(EnergyA, +NoiseFloor, c = 'orange', lw = 0.8, label = '_nolegend_', zorder=0)
		ax2.plot(EnergyA, matched_filter_og, c = 'magenta', lw = 1.2, label = 'matched filter - original', zorder=0)
		ax2.plot(EnergyA, matched_filter, c = 'blue', lw = 1, ls = '--', label = 'matched filter - width subtracted', zorder=0)
		ax2.plot(EnergyA, matched_filter_no_norm, c = 'royalblue', lw = 0.5, ls = '--', label = 'matched filter - not normalied', zorder=0)

		ax2.plot(EnergyA, diff_signed, c = 'green', lw = 0.3, label = 'difference A - B', zorder=0)
		ax2.plot(EnergyA, diff_signed_no_norm, c = 'limegreen', lw = 0.3, ls = '--', label = 'difference A - B (not norm)', zorder=0)
		ax2.set_xlim(0,15)
		ax2.set_ylabel("counts")
		ax1.set_xlabel("Energy (keV)")
		# Get the line legends from the axis
		lines, labels = ax1.get_legend_handles_labels()
		lines2, labels2 = ax3.get_legend_handles_labels()
		# Add a legend to the figure
		ax1.legend(lines + lines2, labels + labels2, framealpha=0.2, loc='upper right', ncol=2)
		ax2.legend(framealpha=0.2, loc='upper right', ncol=2)        
		plt.tight_layout()
		
	if plot_flag == 0:
		fit_records = find_PIXL_diffraction_combined(EnergyA, diff_signed, pmc, NoiseFloor, width_difference, poptA_Widths, poptB_Widths, plot_flag)
		
	if plot_flag >= 0:
		for f in range(len(fit_records)):
			if len(fit_records[f]) != 0:
				fit_data = fit_records[f]
				DiffractionFitsAuto = pd.concat([DiffractionFitsAuto,pd.DataFrame(fit_data)], ignore_index=True)
	if plot_flag == 2:
		plt.savefig(os.path.join(base_dir,"{}_{}_diffraction_fit_plot.svg".format(scan_name, pmc)), bbox_inches='tight')
		plt.show()
		plt.close()		
	if plot_flag == 3:
		plt.savefig(os.path.join(base_dir,"{}_{}_diffraction_fit_plot.svg".format(scan_name, pmc)), bbox_inches='tight')
		plt.close()	
	if plot_flag in [-1, 1]:
		plt.show()
		plt.close()

if plot_flag >= 0:
	#save the output
	out_base = base_dir + "{}".format(scan_name)
	DiffractionFitsAuto.to_excel(os.path.join(base_dir,"{}_Auto_diffraction_ID.xlsx".format(scan_name)), index=False)   
	
