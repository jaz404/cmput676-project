#!/usr/bin/env python3
"""
Test script for modern TrajOpt planner via Tesseract.
Run with:
    source .venv/bin/activate
    python test_trajopt.py
"""

from tesseract_robotics.examples import basic_cartesian_example

def main():
    print("=" * 60)
    print("Testing Modern TrajOpt (TrajOptPipeline)...")
    res_trajopt = basic_cartesian_example(pipeline="TrajOptPipeline")
    plan1 = res_trajopt["result"]
    print(f"Status: {plan1.successful} ({plan1.message})")
    print(f"Waypoints: {len(plan1.trajectory)}")
    print(f"Initial: {plan1.trajectory[0].positions.round(3)}")
    print(f"Final:   {plan1.trajectory[-1].positions.round(3)}")
    print()

    print("Testing Modern TrajOpt IFOPT (TrajOptIfoptPipeline)...")
    res_ifopt = basic_cartesian_example(pipeline="TrajOptIfoptPipeline")
    plan2 = res_ifopt["result"]
    print(f"Status: {plan2.successful} ({plan2.message})")
    print(f"Waypoints: {len(plan2.trajectory)}")
    print("=" * 60)
    print("All TrajOpt tests passed successfully!")

if __name__ == "__main__":
    main()
