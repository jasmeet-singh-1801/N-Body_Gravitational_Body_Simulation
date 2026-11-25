import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
import matplotlib.animation as mpl_animation

def _normalize_colors(n_colors, N: int):
    """
    Make sure the color array matches number of points (N).
    Supports:
      - single color (string)
      - 1D array of length N (numeric values or color names)
      - 2D array (N,3) or (N,4) for RGB/RGBA
      - short palettes (e.g. 8 colors) -> repeated to length N
    """
    if n_colors is None:
        # numeric values -> matplotlib colormap
        return np.arange(N)

    # If a single color string like "blue"
    if isinstance(n_colors, str):
        return n_colors

    c = np.asarray(n_colors)

    # If shape is (k,) or (k,3) or (k,4) and k != N -> repeat/resize
    if c.ndim >= 1 and c.shape[0] != N:
        new_shape = (N,) + c.shape[1:]
        c = np.resize(c, new_shape)

    return c
# Function to animate the n bodies and save a file
def animate_n_bodies_trail(n_vars, n_mass, time_steps, dt, n_colors, box_size, trail_steps, save_path, title_text = 'N-Body Simulation'):
    
    # Create an array of the time at each time step
    t = np.linspace(0, dt * time_steps, time_steps)
    # t_range = range(0, time_steps)

    fig, ax = plt.subplots(1,1, figsize = (10, 5), subplot_kw = {'projection' : '3d', 'facecolor' : (.0, .0, .0)})

    # Define the limits of the graphing area
    ax.set_xlim(-box_size, box_size)
    ax.set_ylim(-box_size, box_size)
    ax.set_zlim(-box_size, box_size)
    # ax.set_xlabel(r"$x$")
    # ax.set_ylabel(r"$y$")
    # ax.set_zlabel(r"$z$")

    # Separate the position variables for the bodies
    x = n_vars[:, 0, 0, 0]
    y = n_vars[:, 0, 1, 0]
    z = n_vars[:, 0, 2, 0]

    N = len(x)
    n_colors = _normalize_colors(n_colors, N)

    # Define the scatter points with the positions of each body at a specific time step
    graph = ax.scatter(x, y, z, c=n_colors)  # , s=n_size

    # Define a list with a line for each body
    n_bodies = range(len(n_mass))
    lines = [ax.plot([],[],[], color = n_colors[n])[0] for n in n_bodies]

    def init():
        # Define the initial positions for the bodies in the scatterplot
        graph._offsets3d = (x, y, z)
        title = ax.set_title(r"$t = 0.00$")

        # Remove grid
        ax.grid(False)

        # Remove colored planes
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        # Remove edges
        ax.xaxis.pane.set_edgecolor('k')
        ax.yaxis.pane.set_edgecolor('k')
        ax.zaxis.pane.set_edgecolor('k')

        # Remove Axis
        ax.set_axis_off()
        return graph, title, lines,

    def update(i):

        # Obtain the positions of the bodies at time step i
        x = n_vars[:, 0, 0, i]
        y = n_vars[:, 0, 1, i]
        z = n_vars[:, 0, 2, i]

        # Update the scatter points with the positions at time i
        graph._offsets3d = (x, y, z)

        # Update the title with the current time
        title = ax.set_title(title_text + r" $t =$"+" {}".format(np.round(t[i], 3)))

        # Update the values for the trail of each scatterpoint
        if i >= trail_steps:
            start = i - trail_steps
        else:
            start = 0

        for n in n_bodies:
            lines[n].set_xdata(n_vars[n, 0, 0, start:i])
            lines[n].set_ydata(n_vars[n, 0, 1, start:i])
            lines[n].set_3d_properties(n_vars[n, 0, 2, start:i])

        return graph, title, lines,

    ani = mpl_animation.FuncAnimation(fig, update, init_func=init, frames=time_steps, interval=50)
    
    if save_path is not None:
        ani.save(save_path, writer='ffmpeg') # for saving the plot as a mp4

    plt.show()