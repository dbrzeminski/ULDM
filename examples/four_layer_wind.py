"""Example: python four_layer_wind.py SUEP FRESH_PATH"""
import argparse
from pathlib import Path
from nbody_uldm import solve_four_layer

if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sensor",choices=["SUEP","SUREF"])
    cli.add_argument("work_dir",type=Path)
    args=cli.parse_args()
    result=solve_four_layer(args.sensor,k=.5,d=1e24,
                            work_dir=args.work_dir)
    for layer,force in zip(result["input"]["layers"], result["material_forces"]):
        print(layer["label"]," Fz/<phi²>_inc =",force[2])
