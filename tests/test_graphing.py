# scripts/test_graphing.py
"""
Test script for the graphing module.
Run this to verify everything works: python scripts/test_graphing.py
"""

import sys
import os
from pathlib import Path

# Add src directory to Python path
project_root = Path(__file__).parent.parent
src_dir = project_root / "src"
sys.path.insert(0, str(src_dir))

import numpy as np
import matplotlib.pyplot as plt

print("="*60)
print("Testing Graphing Module")
print("="*60)
print(f"Project root: {project_root}")
print(f"Python path: {sys.path[0]}")

# Try to import the module
try:
    from nbody_sim import graphing
    print("✓ Successfully imported graphing module")
except ImportError as e:
    print(f"✗ Error importing graphing module: {e}")
    print("\nPossible issues:")
    print("1. Make sure src/nbody_sim/graphing.py exists")
    print("2. Make sure src/nbody_sim/__init__.py exists")
    input("\nPress Enter to exit...")
    sys.exit(1)

def create_test_data():
    """Create simple test data."""
    print("\nCreating test data...")
    
    n_bodies = 3
    time_steps = 100
    dt = 0.1
    
    n_vars = np.zeros((n_bodies, 2, 3, time_steps))
    n_mass = np.array([1.0, 0.5, 0.3])
    
    # Simple circular motion
    for i in range(n_bodies):
        radius = 1.0 + i * 0.3
        omega = 1.0 / (i + 1)
        
        for t in range(time_steps):
            angle = omega * t * dt
            n_vars[i, 0, 0, t] = radius * np.cos(angle)  # x
            n_vars[i, 0, 1, t] = radius * np.sin(angle)  # y
            n_vars[i, 0, 2, t] = 0  # z
            
            # Momenta
            vx = -radius * omega * np.sin(angle)
            vy = radius * omega * np.cos(angle)
            n_vars[i, 1, 0, t] = n_mass[i] * vx  # px
            n_vars[i, 1, 1, t] = n_mass[i] * vy  # py
    
    print(f"✓ Created test data: shape {n_vars.shape}")
    return n_vars, n_mass, time_steps, dt

def run_tests():
    """Run basic tests."""
    n_vars, n_mass, time_steps, dt = create_test_data()
    
    # Create output directory
    output_dir = project_root / "outputs" / "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tests = [
        {
            'name': 'Trajectory plot (XY plane)',
            'plot_type': 'trajectory',
            'plane': 'xy',
            'save_as': 'test_trajectory_xy.png'
        },
        {
            'name': 'Trajectory plot (XZ plane)',
            'plot_type': 'trajectory',
            'plane': 'xz',
            'save_as': 'test_trajectory_xz.png'
        },
        {
            'name': 'Snapshot at t=0',
            'plot_type': 'snapshot',
            'plane': 'xy',
            'time_index': 0,
            'save_as': 'test_snapshot_t0.png'
        },
        {
            'name': 'Snapshot at final time',
            'plot_type': 'snapshot',
            'plane': 'xy',
            'time_index': -1,
            'save_as': 'test_snapshot_final.png'
        },
        {
            'name': 'Phase space plot',
            'plot_type': 'phase_space',
            'save_as': 'test_phase_space.png'
        },
    ]
    
    print("\nRunning tests...")
    for i, test in enumerate(tests):
        print(f"\n{i+1}. {test['name']}")
        try:
            fig = graphing.plot_simulation(
                n_vars=n_vars,
                n_mass=n_mass,
                time_steps=time_steps,
                dt=dt,
                plot_type=test['plot_type'],
                plane=test.get('plane', 'xy'),
                time_index=test.get('time_index'),
                title=test['name'],
                save_path=output_dir / test['save_as'],
                show=False
            )
            print(f"   ✓ Created and saved to: outputs/test/{test['save_as']}")
            plt.close(fig)
        except Exception as e:
            print(f"   ✗ Error: {e}")
    
    return True

def test_with_real_simulation():
    """Test with actual simulation data if available."""
    print("\n" + "="*50)
    print("Testing with real simulation module")
    print("="*50)
    
    try:
        from nbody_sim import scenarios, config, simulation
        
        # Load a scenario
        print("\nLoading 'figure-8' scenario...")
        n_vars, n_mass = scenarios.consult_scenario(
            scenario_name='figure-8',
            time_steps=100
        )
        
        if n_vars is None:
            print("✗ Could not load 'figure-8' scenario")
            print("Trying random scenario...")
            n_vars, n_mass = scenarios.random_scenario(
                n_bodies=3, time_steps=100
            )
        
        # Run simulation
        print("Running simulation...")
        n_vars = simulation.velocity_verlet_integrator(
            n_vars, n_mass, len(n_mass), 100, config.DT, config.G
        )
        
        # Create plots
        output_dir = project_root / "outputs" / "simulation_test"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\nCreating plots from real simulation...")
        
        # Trajectory plot
        fig1 = graphing.plot_simulation(
            n_vars=n_vars,
            n_mass=n_mass,
            time_steps=100,
            dt=config.DT,
            plot_type='trajectory',
            plane='xy',
            title='Figure-8 Simulation - Trajectories',
            save_path=output_dir / 'figure8_trajectories.png',
            show=False
        )
        plt.close(fig1)
        
        # Snapshot at final time
        fig2 = graphing.plot_simulation(
            n_vars=n_vars,
            n_mass=n_mass,
            time_steps=100,
            dt=config.DT,
            plot_type='snapshot',
            plane='xy',
            time_index=-1,
            title='Figure-8 Simulation - Final Positions',
            save_path=output_dir / 'figure8_final.png',
            show=False
        )
        plt.close(fig2)
        
        print(f"✓ Created real simulation plots in: outputs/simulation_test/")
        return True
        
    except ImportError as e:
        print(f"✗ Could not import simulation modules: {e}")
        return False
    except Exception as e:
        print(f"✗ Error during simulation test: {e}")
        return False

def main():
    """Main function."""
    # Run basic tests
    success = run_tests()
    
    if success:
        # Ask about running simulation test
        response = input("\nRun test with real simulation? (y/n): ").lower()
        if response == 'y':
            test_with_real_simulation()
    
    print("\n" + "="*60)
    print("TEST COMPLETED")
    print("="*60)
    print("\nCheck the outputs/test/ folder for generated plots.")
    print("You can now use the graphing module in your simulations.")

if __name__ == "__main__":
    main()