import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Simulation Parameters --------------------------------------------------------
size = 100  # Plot size extent (-size to size)
gravity = 10.0  # Gravity/Mouse attraction magnitude
radius = 0.5  # Particle radius (used for calculation, not for rendering)
rebuild_freq = 10  # Rebuild the cell list every N frames
frame_counter = 0 # To count the frames until rebuild_freq

# User Input Parameters --------------------------------------------------------

# Time Step Input (for Slow motion)  --------
while True:
    DT = input("\nDo you want the simulation to run in slow-motion? (Y/N)\n") # Time step
    if DT.lower() == "y":
        DT = 0.01
        break
    elif DT.lower() == "n":
        DT = 0.1
        break
    print("Invalid input")

# Viscosity Input  --------
viscosity_dict = {"air": 1, "water": 0.7, "goo": 0.1}
while True:
    viscosity = input("\nWould you like to simulate air, water, or goo?\n")  # Coefficient for wall bounce elasticity
    if viscosity.lower() in viscosity_dict.keys():
        viscosity = viscosity_dict[viscosity.lower()]
        break
    print("Invalid input")

# Particle Count Input  --------
while True:
    num_particles = input("\nHow many particles would you like this sim to run? \n")
    try:
        num_particles = int(num_particles)
        break
    except ValueError:
        print("Invalid input")

# Particle Data --------------------------------------------------------
# Initialize positions randomly
x_arr = np.random.uniform(-size + 1, size - 1, num_particles)
y_arr = np.random.uniform(-size + 1, size - 1, num_particles)

# Initialize velocities to zero
vx_arr = np.zeros(num_particles)
vy_arr = np.zeros(num_particles)


# Grid Management Classes --------------------------------------------------------
class Cell:
    """A single cell in the spatial partitioning grid."""

    def __init__(self, name, x_start, y_start):
        self.name = name
        self.x_start = x_start
        self.y_start = y_start
        # Stores the indices (0 to num_particles-1) of particles within this cell.
        self.particle_indices = []

    def clear(self):
        """Clear the list of particle indices for a rebuild."""
        self.particle_indices.clear()

    def add(self, index):
        """Add a particle index to this cell."""
        self.particle_indices.append(index)


class GridManager:
    """Manages the spatial partitioning grid structure."""
    global num_particles, size, radius, x_arr, y_arr, vx_arr, vy_arr

    def __init__(self, num_particles, size, radius):
        self.size = size
        self.radius = radius
        self.num_particles = num_particles
        self.cell_list = []
        self.cell_dict = {}

        # Cell List parameters: ensure the cell size is at least 2*radius for collisions
        min_cells = np.ceil(num_particles / 20)
        self.dim = int(np.ceil(np.sqrt(min_cells)))
        # Make sure the cell length is >= 2*radius, which is necessary for the neighbor check (3x3 grid)
        self.length = max(2 * self.size / self.dim, 2 * self.radius)
        self.dim = int(np.ceil(2 * self.size / self.length))  # Recalculate dimension based on final length

        # Create all cells and store them in both a list and a dict for lookup
        for col in range(self.dim):
            for row in range(self.dim):
                name = str(col) + '_' + str(row)
                cell = Cell(name=name,
                            x_start=-self.size + col * self.length,
                            y_start=self.size - row * self.length)
                self.cell_list.append(cell)
                self.cell_dict[name] = cell

    def rebuild(self, x_arr, y_arr):
        """Clear all cells and re-assign all particles."""

        # 1. Clear all particle lists
        for cell in self.cell_list:
            cell.clear()

        # 2. Cell Index Calculation
        # Distance from left edge (x=-size)
        dist_x = x_arr - (-self.size)
        # Distance from top edge (y= size)
        dist_y = self.size - y_arr

        # Calculate cell indices
        id_x = np.floor(dist_x / self.length).astype(int)
        id_y = np.floor(dist_y / self.length).astype(int)

        # Clip indices to prevent exceeding the dimension bounds
        id_x = np.clip(id_x, 0, self.dim - 1)
        id_y = np.clip(id_y, 0, self.dim - 1)

        # 3. Create cell name/ID array
        cell_ids = id_x.astype(str) + '_' + id_y.astype(str)

        # 4. Final assignment loop
        particle_indices = np.arange(self.num_particles)

        # Use a list of (cell_id, particle_index) tuples for efficient processing
        assignments = np.column_stack((cell_ids, particle_indices)).tolist()

        for cell_id, index_str in assignments:
            # Look up cell by name and add the integer index
            self.cell_dict[cell_id].add(int(index_str))

        # Return the cell indices array for collision checks
        return id_x, id_y

# Called inside of update function
# Used for collision detection
def get_neighbor_cell_ids(id_x, id_y, dim):
        neighbors = []
        # We only need to check the 3x3 surrounding cells (including the particle's own cell)
        # because the cell length is guaranteed to be >= 2*radius.
        # Note: Particle is located at n = 0x0 (center of 3x3 grid)
        for dx in (-1, 0, 1): # Rows of neighbors
            for dy in (-1, 0, 1): # Columns of neighbors
                nx = id_x + dx # Horizontal ID of neighboring cell
                ny = id_y + dy # Vertical ID of neighboring cell

                if 0 <= nx < dim and 0 <= ny < dim:
                    # Checks if neighbor is within bounds
                    # Prevents issues w/ edge cases at boundaries (2x2 @ corner, 3x2 @ top/bot, 2x3 @ left/right)
                    neighbors.append((nx, ny))
        return neighbors

# Initialize the Grid Manager and perform the first build
grid = GridManager(num_particles, size, radius)
current_id_x, current_id_y = grid.rebuild(x_arr, y_arr)


# MatPlotLib setup --------------------------------------------------------

fig, ax = plt.subplots()
ax.set_xlim(-size, size)
ax.set_ylim(-size, size)
ax.set_title(f"Particle Simulation (N={num_particles})")
scatter_plot = ax.scatter(x_arr, y_arr, s=1, c='blue', marker='o', alpha=0.8) # Creates scatter plot using particle positions


# Gravity-Well Interactions --------------------------------------------------------

# Mouse Data -----
mouse_held = False
mouse_pos = (0, 0)  # Initialize to center

# Awaits user mouse-click and updates mouse position using matplotlib
def on_press(event):
    global mouse_held, mouse_pos
    if event.inaxes == ax:
        mouse_pos = (event.xdata, event.ydata)
        mouse_held = True

# Awaits mouse button release using matplotlib
def on_release(event):
    global mouse_held
    mouse_held = False

# Updates mouse position using matplotlib
def on_motion(event):
    global mouse_pos
    if event.inaxes == ax:
        mouse_pos = (event.xdata, event.ydata)

# MatPlotLib Events -----
fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("motion_notify_event", on_motion)

# Gravity Functions -----
while True:
    gravity_sim = input(
        "\nGravity mode:\n"
        "  1 = Newtonian (distance-weighted)\n"
        "  2 = Direction-only (constant magnitude)\n"
        "Choose 1 or 2: "
    )
    if gravity_sim in ("1", "2"):
        gravity_sim = int(gravity_sim)
        break
    print("Invalid input")

def newtonian_gravity(x_arr, y_arr, mouse_pos, strength):
    # Solves Equations of motion using Newtons Laws of gravitation
    gx, gy = mouse_pos
    dx = gx - x_arr
    dy = gy - y_arr

    dist2 = dx*dx + dy*dy + 1e-8

    a_gx = strength * dx / dist2
    a_gy = strength * dy / dist2
    return a_gx, a_gy


def direction_only_gravity(x_arr, y_arr, mouse_pos, strength):
    # Solves Equations of motion assuming force is a constant
    gx, gy = mouse_pos
    dx = gx - x_arr
    dy = gy - y_arr

    dist = np.sqrt(dx*dx + dy*dy) + 1e-8
    dx /= dist
    dy /= dist

    a_gx = strength * dx
    a_gy = strength * dy
    return a_gx, a_gy


# Main Update Function --------------------------------------------------------

def update(frame):
    global x_arr, y_arr, vx_arr, vy_arr
    global frame_counter, current_id_x, current_id_y, grid

    # 1. Grid Rebuild -----
    if frame_counter % rebuild_freq == 0:
        # Rebuild cell lists only every N frames for efficiency
        current_id_x, current_id_y = grid.rebuild(x_arr, y_arr)
        frame_counter = 1
    else:
        frame_counter += 1

    # 2. Forces & Acceleration -----

    if gravity_sim == 1:
        gravity_fn = newtonian_gravity
    else:
        gravity_fn = direction_only_gravity

    # Base acceleration (default gravity)
    a_gx = np.zeros(num_particles)
    a_gy = np.zeros(num_particles)

    if not mouse_held:
        a_gy[:] = -gravity
    else:
        g_x, g_y = gravity_fn(x_arr, y_arr, mouse_pos, gravity)
        a_gx += g_x
        a_gy += g_y

    # Apply acceleration to velocities
    vx_arr += a_gx * DT
    vy_arr += a_gy * DT

    # 3. Particle-In-Cell Modeled Collisions -----
    r2 = (2 * radius) ** 2

    for i in range(num_particles):
        ix = current_id_x[i]
        iy = current_id_y[i]

        neighbor_cells = get_neighbor_cell_ids(ix, iy, grid.dim)

        xi = x_arr[i]
        yi = y_arr[i]

        for nx, ny in neighbor_cells:
            cell_name = f"{nx}_{ny}"
            cell = grid.cell_dict[cell_name]

            for j in cell.particle_indices:
                if j <= i:
                    continue

                dx = x_arr[j] - xi
                dy = y_arr[j] - yi
                dist2 = dx * dx + dy * dy

                if dist2 < r2: # Solves Equations of Motion for particle collision
                    dist = np.sqrt(dist2) + 1e-8

                    # Normal
                    x_n = dx / dist
                    y_n = dy / dist

                    # Relative velocity
                    rvx = vx_arr[j] - vx_arr[i]
                    rvy = vy_arr[j] - vy_arr[i]

                    vn = rvx * x_n + rvy * y_n

                    # Skip separating particles
                    if vn > 0:
                        continue

                    # Elastic impulse
                    impulse = -(1 + viscosity) * vn * 0.5 # Impulse divided by 2 for equal mass (Cons. of Momentum)

                    vx_arr[i] -= impulse * x_n
                    vy_arr[i] -= impulse * y_n
                    vx_arr[j] += impulse * x_n
                    vy_arr[j] += impulse * y_n

                    # Positional correction (prevents sticking)
                    overlap = 2 * radius - dist
                    correction = 0.5 * overlap

                    x_arr[i] -= correction * x_n
                    y_arr[i] -= correction * y_n
                    x_arr[j] += correction * x_n
                    y_arr[j] += correction * y_n

    # 4. Position Step  ------
    x_arr += vx_arr * DT
    y_arr += vy_arr * DT

    # 5. Wall Bounce Detection ------

    # X-Boundaries Check and Response
    # Creates boolean array of particles that went past RIGHT or LEFT boundary using NumPy array
    # Indexes unaltered, arrays map onto and are one-to-one with original particle indexes
    bounce_x_right = x_arr > size
    bounce_x_left = x_arr < -size

    # If bounce_x_right or bounce_x_left, particle velocity reflected with damping
    vx_arr[bounce_x_right | bounce_x_left] *= -viscosity

    # Clamp position to boundary
    # Prevents particles from sticking to boundary and clipping through
    x_arr = np.clip(x_arr, -size, size)

    # Y-Boundaries Check and Response
    # Creates boolean array of particles that went past TOP or BOTTOM boundary using NumPy array
    # Indexes unaltered, arrays map onto and are one-to-one with original particle indexes
    bounce_y_top = y_arr > size
    bounce_y_bottom = y_arr < -size

    # If bounce_x_top or bounce_x_bottom, particle velocity reflected with damping
    vy_arr[bounce_y_top | bounce_y_bottom] *= -viscosity

    # Clamp position to boundary
    # Prevents particles from sticking to boundary and clipping through
    y_arr = np.clip(y_arr, -size, size)

    # 6. UPDATE PLOT -----
    # Update the single scatter plot with all new positions
    scatter_plot.set_offsets(np.column_stack((x_arr, y_arr)))

    return [scatter_plot]

ani = FuncAnimation(fig, update, frames=None, blit=True, interval=1, cache_frame_data=False)

plt.show()

