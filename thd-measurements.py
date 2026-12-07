#!/usr/bin/env python
import scipy.io.wavfile as wavfile
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use("science")

max_24bit = 2147483392

def pcmToFloat(data):
    return data / 2147483392


def windowedRMS(data, window_size):
    squared_data = np.square(data)
    window = np.ones(int(window_size)) / float(window_size)
    return np.sqrt(np.convolve(squared_data, window, "valid"))

def linToDb(data):
    return 20*np.log10(data)

print("reading files")
sample_rate, silence_data = wavfile.read("./sine-fade-silence.wav")
_, signal_data = wavfile.read("./sine-fade-signal.wav")
_, notched_data = wavfile.read("./sine-fade-thd+n.wav")


# idek what window size to use. my method here is a bit wishy washy anyway
bins = 1000
length = silence_data.shape[0]
window_size = length/bins

#sweep_frequency = 997
#window_size = sample_rate/sweep_frequency

print("calculating RMS")
silence_rms_l = windowedRMS(pcmToFloat(silence_data[:,0]), window_size)
silence_rms_r = windowedRMS(pcmToFloat(silence_data[:,1]), window_size)
signal_l_rms = windowedRMS(pcmToFloat(signal_data[:,0]), window_size)
signal_r_rms = windowedRMS(pcmToFloat(signal_data[:,1]), window_size)
notched_l_rms = windowedRMS(pcmToFloat(notched_data[:,0]), window_size)
notched_r_rms = windowedRMS(pcmToFloat(notched_data[:,1]), window_size)


windowed_len = len(silence_rms_l)

print("calculating THD+n")
thd_n_l = notched_l_rms / signal_l_rms
thd_n_r = notched_r_rms / signal_r_rms

print("plotting")
fig, ax = plt.subplots()
ax.plot(linToDb(signal_l_rms), linToDb(thd_n_l), label="Left Channel")
ax.plot(linToDb(signal_r_rms), linToDb(thd_n_r), label="Right Channel")

thd_n_l_min = linToDb(np.min(thd_n_l))
thd_n_r_min = linToDb(np.min(thd_n_r))
noise_floor = linToDb(np.average(silence_rms_l))

ax.axhline(noise_floor, label="Measurement Limit", linestyle="dashed", color="red")
ax.annotate(f"{noise_floor:.2f} dB", (-80, noise_floor+1), color="red")

ax.axhline(thd_n_l_min, label="THD+n", linestyle="dashed", color="green")
ax.annotate(f"{thd_n_l_min:.2f} dB", (-80, thd_n_l_min+1), color="green")

# Weird stuff happening at low signal level and high signal level
# low signal level -> signal below noise floor. notched vs band passed signals
# are both just noise
# high level signal -> windowing artifact
ax.set_xlim(-95, -10)
ax.set_ylim(-100, 0)
ax.set_ylabel("THD+n (dB)")
ax.set_xlabel("Input Level (dBFS)")
fig.set_size_inches(6, 4)
fig.savefig("thd_n.svg")
fig.savefig("thd_n.png")
ax.legend()
plt.show()
