import traci

sumoBinary = "sumo"

sumoCmd = [
    sumoBinary,
    "-c",
    "test.sumocfg"
]

traci.start(sumoCmd)

print("Connected to SUMO")

for step in range(10):
    traci.simulationStep()

traci.close()

print("Simulation finished")