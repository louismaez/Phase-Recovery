# Louis Maez
# 23 November 2026
# Physics 263
# Multi-height Phase Retrieval
# Gerchberg-Saxton algorithm

# Run the test() code block to begin the algorithm. 

import numpy as np
import matplotlib.pyplot as plt
import skimage as ski

# Select two images
# One forms amplitude
# The other forms phase, scaled to [0,2pi]
moon = ski.data.moon().astype(np.float64)  
camera = ski.data.camera().astype(np.float64)
A_true = moon#/np.max(moon) At first I scaled this to [0,1], which made for messy recovery. I don't remember why I tried that. 
phi_true = (camera/np.max(camera))*2*np.pi  

# Define variables
# N, M  : image size
# u0    : Initial image guess, measured amplitude and zero phase
# lamb  : laser wavelength
# dx    : pixel pitch (distance between pixel centers)
# K     : number of image planes
# z0    : first plane distance
# dz    : step size between planes
# z_list: array of plane values
N, M = moon.shape
u0 = np.ones((N, M), dtype=np.complex64)
u0_guess = np.ones((N,M), dtype=np.complex64) 
lamb = 0.658e-6       
noise_sigma = 0.02
np.random.seed(27)  # Keep random noise reproducible
dx = 1.67e-6 
K = 7  
z0 = 150e-6 
dz = 15e-6  
z_list = np.zeros(K)
for i in range(K):    
    z_list[i] = z0 + (i * dz)

# Arrays to keep track of errors
global_Err_hist = [] 
plane_Err_hist = []

print("GS Algorithm ready. Type test() to begin. Defaults to 50 iterations.")

def test():
    E0_true = simulateObject(A_true, phi_true)
    I_stack = simulateMeasurements(E0_true, dx, lamb, z_list, noise_sigma)

    gsPhaseRetrieval(u0_guess, I_stack, z_list, dx, lamb)

    plt.plot(global_Err_hist)
    plt.ylim(0,10)
    plt.grid(True)
    plt.ylabel("Global Error")
    plt.xlabel("Iterations")
    plt.title("Global Error History")
    plt.show()

    plt.plot(plane_Err_hist)
    plt.ylim(0,15)
    plt.grid(True)
    labels = ['1', '2', '3', '4', '5', '6', '7']
    plt.legend(labels)
    plt.ylabel("Error")
    plt.xlabel("Iterations")
    plt.title("Plane Residuals")
    plt.show()

    # This block displays the propogated image at each plane.
    #for i in range(len(z_list)):
    #    displayImage(I_stack[:, :, i], title=f"Measurement at z = {z_list[i]*1e6:.1f} um")

    

# Angular Spectrum Method from handout
# Input:
# u0    : NxM complex field at the object plane (amp = sqrt(intensity), phase in rad)
# dx    : Pixel pitch (distance from center of one pixel to the center of another
# lamb  : wavelength (meters)
# z     : propogation distance, positive is forward (meters)
# Output:
# u     : NxM complex field at distance d from object plane
def propagateASM(u0,dx,lamb,z):
    #Spatial frequency grids
    fx = np.arange(-np.floor(M/2), np.ceil(M/2))/(M*dx) 
    fy = np.arange(-np.floor(N/2), np.ceil(N/2))/(N*dx)
    FX, FY = np.meshgrid(fx, fy) 

    #Transfer function H(fx, fy; z)
    k = (2*np.pi)/lamb     
    arg = 1-(lamb*FX)**2 - (lamb*FY)**2
    kz = k * np.sqrt(arg)
    H = np.exp((0+1j) * z * kz) # imaginary number is denoted j in python
    
    # Forward FFT, multiply, inverst FFT
    U0 = np.fft.fftshift(np.fft.fft2(u0)) 
    Uz = U0 * H
    u = np.fft.ifft2(np.fft.ifftshift(Uz))
    return u

# returns simulated image with all the phase info.
def simulateObject(A_true, phi_true):
    E0_true = A_true * np.exp((0+1j)*phi_true)
    return E0_true 

# returns what a camera would actually detect: intensities but no phase info.
def simulateMeasurements(E0_true, dx, lamb, z_list, noise_sigma):
    I_stack = np.zeros((N, M, len(z_list)), dtype = np.float64)
    for k in range(len(z_list)):
        Ek = propagateASM(E0_true, dx, lamb, z_list[k])
        I_stack[:,:,k]  = np.maximum(np.abs(Ek)**2 + np.random.normal(0,noise_sigma,
                                                      size = Ek.shape), 0.0)
        # np.maximum() prevents negative values created from adding noise near zero values but it clips the image, creating artifacts
        # I considered adding/subtracting a pedestal value before/after calculations as I often do for astronomy image reductions 
        # bias frame subtraction has similar issues w/ negative of NaN values
    return I_stack 


# checks how far off the amp from a recovered amp image is from the measured amp image
# Pass uk and Amp calculated in gsPhaseRetrieval to errorMetrics to avoid recalculation
def errorMetrics(u0, I_stack, z_list, dx, lamb, uk, A_meas):
    per_plane_RMSE = np.zeros(len(z_list))
    # propogates iamge u to a plane K
    for k in range(len(z_list)):
        uk = propagateASM(u0, dx, lamb, z_list[k]) 
        Amp_uk = np.abs(uk)
        per_plane_RMSE[k] = np.sqrt(np.mean((Amp_uk - A_meas[:,:,k])**2))

    global_Err = np.mean(per_plane_RMSE)
    return per_plane_RMSE, global_Err

# Main GS algorithm
# initialize global_Err hi above empirically chosen tolerance
# HARSTOP counter to prevent infinite loop if error diverges
# copy initial guess to u0_rec
def gsPhaseRetrieval(u0_guess, I_stack, z_list, dx, lamb):
    global_Err = 10 
    Err_tolerance = 2  
    N, M, k = I_stack.shape
    u0_rec = u0_guess.copy() 
    A_meas = np.sqrt(np.abs(I_stack)) 
    HARDSTOP = 0 

    # Basic idea:
    # guess phi
    # prop to k, keep A_meas at k but replace phi at k
    # prop to 1. repeat until the error falls.
    while global_Err > Err_tolerance and HARDSTOP < 150:

        # propogate to first plane at z0 and guess measured amplitude with phase of 0
        uk = propagateASM(u0_rec, dx, lamb, z0)
        uk = A_meas[:,:,0] * np.exp((0+1j) * np.angle(uk))
        
        #forward plane 1 to K
        for k in range(1, len(z_list)):
            uk = propagateASM(uk, dx, lamb, dz)
            uk = A_meas[:,:,k] * np.exp((0+1j) * np.angle(uk))

        #backward back to plane 1
        for k in range(len(z_list)-1,0,-1): 
            uk = propagateASM(uk, dx,lamb, -dz)
            uk = A_meas[:,:,k-1] * np.exp((0+1j) * np.angle(uk))

        #this propagates back to the starting point (loop only gets it to z_list[0]
        u0_rec = propagateASM(uk, dx, lamb, -z0) 

        #adds kth error to error arrays
        per_plane_RMSE, global_Err = errorMetrics(u0_rec, I_stack, z_list, dx, lamb, uk, A_meas)
        global_Err_hist.append(global_Err) 
        plane_Err_hist.append(per_plane_RMSE)
        print(f"Iteration: {HARDSTOP}")
        HARDSTOP += 1

    # display images to check for success or failure
    Amp_rec = np.abs(u0_rec)
    phi_rec = np.angle(u0_rec)
    displayImage(Amp_rec, "Recovered Amplitude Image")
    displayImage(phi_rec, "Recovered Phase Image")
        
    return u0_rec, global_Err_hist, plane_Err_hist

# Function to plot images in a standard form
def displayImage(image, title = ""):   
    plt.imshow(image, cmap = 'gray')
    plt.tight_layout()
    plt.title(title)
    plt.colorbar()
    plt.axis('on')
    plt.show()

# converts complex array back into image
def displayRecoveredImages(u0_rec): 
    Amp_rec = np.abs(u0_rec)
    phi_rec = np.angle(u0_rec)
    displayImage(Amp_rec)
    displayImage(phi_rec)
