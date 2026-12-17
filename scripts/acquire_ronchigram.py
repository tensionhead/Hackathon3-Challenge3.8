import temview as tv
import matplotlib.pyplot as plt
import time

tem = tv.connect("headless")

# Inspect available modes and current settings
print(tem.info())
print(tem.state())

tem.challenge("corrector-ronch", 42)
tem.set(mode="ronch", corrector=True, realistic=False)


fig, ax = plt.subplots()

for a2 in [0, 100, 200, 300, 400]:
    tem.aberrations(A2=(a2, 0))

    acq = tem.acquire()
    ronchigram = acq.image

    ax.clear()
    ax.imshow(ronchigram, cmap="gray")
    ax.set_title(f"A2 = {a2} nm")
    plt.pause(0.5)
