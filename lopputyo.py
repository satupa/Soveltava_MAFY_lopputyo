import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from math import sqrt, radians, cos, sin, asin
import folium

st.title('Fysiikan loppuprojekti')

# projekti pyöritettävissä githubista
BASE = "https://raw.githubusercontent.com/satupa/Soveltava_MAFY_lopputyo/main/"
ACC_URL = BASE + "Linear%20Acceleration.csv"
LOC_URL = BASE + "Location.csv"

df_acc = pd.read_csv(ACC_URL)
df_loc = pd.read_csv(LOC_URL)

# kiihtyvyys
st.header('Askelmittaus - Kiihtyvyysdata')
plt.figure(figsize=(14,10))
plt.subplot(3,1,1)
plt.plot(df_acc['Time (s)'], df_acc['Linear Acceleration x (m/s^2)'])
plt.ylabel('Acceleration x')
plt.subplot(3,1,2)
plt.plot(df_acc['Time (s)'], df_acc['Linear Acceleration y (m/s^2)'])
plt.ylabel('Acceleration y')
plt.subplot(3,1,3)
plt.plot(df_acc['Time (s)'], df_acc['Linear Acceleration z (m/s^2)'])
plt.ylabel('Acceleration z')
plt.title('Askelmittaus')
plt.xlabel('Aika [s]')
st.pyplot(plt.gcf())

# filter
def butter_lowpass_filter(data, cutoff, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

# askelmäärä
st.header('Askelmäärä')
data = df_acc['Linear Acceleration x (m/s^2)']
T_tot = df_acc['Time (s)'].max()
n = len(df_acc['Time (s)'])
fs = n/T_tot
nyq = fs/2
order = 3
cutoff = 1/0.25
data_filt = butter_lowpass_filter(data, cutoff, nyq, order)

plt.figure(figsize=(12,4))
plt.plot(df_acc['Time (s)'], data, label='data')
plt.plot(df_acc['Time (s)'], data_filt, label='suodatettu data')
plt.axis([40,60,-3,3])
plt.grid()
plt.legend()
st.pyplot(plt.gcf())

askelet = 0
for i in range(n-1):
    if data_filt[i]/data_filt[i+1] < 0:
        askelet += 1/2

st.write(f'Askelten määrä: {askelet}')

# Haversine
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371
    return c * r

# etäisyydet
df_loc['dist'] = np.zeros(len(df_loc))
df_loc['time_diff'] = np.zeros(len(df_loc))

for i in range(1, len(df_loc)-1):
    df_loc.loc[i, 'dist'] = haversine(df_loc['Longitude (°)'][i], df_loc['Latitude (°)'][i], df_loc['Longitude (°)'].iloc[i+1], df_loc['Latitude (°)'].iloc[i+1]) * 1000
    df_loc.loc[i, 'time_diff'] = df_loc['Time (s)'][i+1] - df_loc['Time (s)'][i]
    df_loc['velocity'] = df_loc['dist'] / df_loc['time_diff']
    df_loc['tot_dist'] = np.cumsum(df_loc['dist'])

# kokonaismatka
matka_m = df_loc['tot_dist'].iloc[-1]
st.header('Matka')
st.write(f"Matka: {matka_m} m")

# keskinopeus
kokonaisaika_s = df_loc['Time (s)'].iloc[-1] - df_loc['Time (s)'].iloc[0]
keskinopeus_ms = matka_m / kokonaisaika_s
keskinopeus_kmh = keskinopeus_ms * 3.6
st.header('Keskinopeus')
st.write(f"Keskinopeus: {keskinopeus_ms} m/s")
st.write(f"Keskinopeus: {keskinopeus_kmh} km/h")

# askelpituus
askelpituus_m = matka_m / askelet
st.header('Askelpituus')
st.write(f"Askelpituus: {askelpituus_m} m/askel")

# Tehospektri
st.header('Tehospektri')
t = df_acc['Time (s)'].to_numpy()
f1 = df_acc['Linear Acceleration x (m/s^2)'].to_numpy()
f2 = df_acc['Linear Acceleration y (m/s^2)'].to_numpy()
f3 = df_acc['Linear Acceleration z (m/s^2)'].to_numpy()

f = np.sqrt(f1**2 + f2**2 + f3**2)
f_sum = f1 + f2 + f3
f_sum = f_sum - np.mean(f_sum)

N = len(f)
fourier = np.fft.fft(f, N)
psd = fourier * np.conj(fourier) / N
d = np.mean(np.diff(t))
freq = np.fft.fftfreq(N, d)
plt.figure()
plt.plot(freq, np.real(psd))
plt.title('PSD')
st.pyplot(plt.gcf())

L = np.arange(1, int(np.floor(N/2)), dtype=int)
PSD = np.array([freq[L], psd[L].real])
plt.figure(figsize=(12,4))
plt.plot(PSD[0, :] * 2 * np.pi, PSD[1, :])
plt.grid()
plt.ylabel('teho')
plt.xlabel('kulmataajuus')
st.pyplot(plt.gcf())

# kartta
st.header('Kartta')
start_lat = df_loc['Latitude (°)'].mean()
start_long = df_loc['Longitude (°)'].mean()
my_map = folium.Map(location=[start_lat, start_long], zoom_start=14)
folium.PolyLine(df_loc[['Latitude (°)', 'Longitude (°)']].values.tolist(), color="blue", weight=2.5, opacity=1).add_to(my_map)
my_map.save('kartta.html')
st.components.v1.html(my_map._repr_html_(), height=600)