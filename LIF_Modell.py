
import numpy as np
import matplotlib.pyplot as plt


def simulation_lif(current_input):

    #Parameters

    membrane_mv = -70
    rest_potential = -70
    threshold = -50
    resistance = 10  # MOhm
    tau = 20  # Time constant in ms
    dt = 0.1  # Time step in ms
    refractory_period = 2.0  # Refractory period in ms
    refractory_steps_remaining = 0

    membrane_potentials = []
    spikes = []

    #k is the index of the current time step
    #I is the input current at the current time step

    for k, I in enumerate(current_input):

        t = (k + 1) * dt  #Current time in ms

        if refractory_steps_remaining > 0:
            membrane_mv = rest_potential
            refractory_steps_remaining -= 1

        else:

            # Calculate the instantaneous rate of change of the membrane potential
            rate_of_change = (
                -(membrane_mv - rest_potential)
                + I * resistance
            ) / tau

            # Calculate the membrane potential using the explicit Euler method

            membrane_mv = membrane_mv + rate_of_change * dt

            # Check whether the membrane potential reaches or exceeds the threshold
           
            if membrane_mv >= threshold:

                # Generate a spike and reset the membrane potential to its resting potential
                membrane_mv = rest_potential

                # Start the refractory period
                refractory_steps_remaining = round(
                    refractory_period / dt
                )

                spikes.append(t)

        membrane_potentials.append(membrane_mv)

    return membrane_potentials, spikes


# Constant input current of 3 nA over 100 ms
# With dt = 0.1 ms this results in 1000 time steps

current_input = [3] * 1000

membrane_potentials, spikes = simulation_lif(current_input)

print("Number of spikes:", len(spikes))
print("Number of measurements:", len(membrane_potentials))


# Create the time axis

dt = 0.1
time = np.arange(1, len(membrane_potentials) + 1) * dt


# Plot the membrane potential

plt.figure(figsize=(12, 5))

plt.plot(
    time,
    membrane_potentials,
    label="Membrane potential"
)

plt.axhline(
    y=-50,
    color="red",
    linestyle="--",
    label="Threshold"
)

plt.xlabel("Time (ms)")
plt.ylabel("Membrane potential (mV)")
plt.title("Leaky Integrate-and-Fire Neuron")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()
