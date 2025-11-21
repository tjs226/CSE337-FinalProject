import time
from truck_env.truck_env import SimpleTruckEnv
import pybullet as p

def main():
    env = SimpleTruckEnv(track_length=50.0)

    while True:
        keys = p.getKeyboardEvents()

        if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
            action = 1
        elif p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
            action = 2
        else:
            action = 0

        obs, reward, done, _, _ = env.step(action)

        if done:
            print("Truck landed on its back! Simulation ended.")
            break

        time.sleep(1/240)

if __name__ == "__main__":
    main()
