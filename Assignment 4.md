

# Assignment 4: N-Body simulation

Submission deadline (see detailes below): Monday, Dec 8, 10am

Write an N-body code in 2D in Fortran using OpenMP to parallelize. Make the code run efficient, add appropriate visualization, perform code verification and demonstrate parallel scaling. Setup an interesting problem with your code, such as two toy galaxies revolving around each other and merging. 

### Problem Description

Simulate the gravitational interaction of $N$ particles (representing stars, planets, or celestial bodies) in 2D space. Each particle experiences gravitational forces from all other particles according to Newton's law of universal gravitation.

**Physics Background:**

The gravitational force between two particles $i$ and $j$ is given by:
$$
\vec{F}_{ij} = -G \frac{m_i m_j}{r_{ij}^3} \vec{r}_{ij}
$$

where:
- $G$ is the gravitational constant (set $G = 1$ for simplicity)
- $m_i$, $m_j$ are the masses of particles $i$ and $j$
- $\vec{r}_{ij} = \vec{r}_j - \vec{r}_i$ is the displacement vector from particle $i$ to $j$
- $r_{ij} = |\vec{r}_{ij}|$ is the distance between particles

The total force on particle $i$ is the sum of forces from all other particles:
$$
\vec{F}_i = \sum_{j \neq i} \vec{F}_{ij}
$$

The equations of motion are:
$$
\frac{d\vec{r}_i}{dt} = \vec{v}_i, \quad \frac{d\vec{v}_i}{dt} = \frac{\vec{F}_i}{m_i}
$$

**Computational Characteristics:**
- **Time complexity:** $O(N^2)$ - each particle interacts with all others
- **Highly parallelizable:** Force calculation for each particle is independent
- **Compute-intensive:** Each force calculation requires square root, divisions, multiplications
- **Minimal data dependency:** Only position/velocity arrays need to be shared

**Why This Problem is Ideal for OpenMP:**
- Each particle's force calculation can be computed independently
- The $O(N^2)$ complexity means lots of FLOPs relative to memory access
- Embarrassingly parallel in the force computation phase
- Easy to visualize and verify results

#### Implementation Steps

**LLM Usage Policy:** You are encouraged to use LLMs (like ChatGPT, Claude, etc.) to help generate code for this assignment. Without such tools, the task is too ambitious for the time available. The learning goals include:
- Understanding how to effectively prompt and guide LLMs for scientific computing tasks
- Critically evaluating and testing LLM-generated code
- Modifying and adapting code to meet specific requirements

**However, you must:**
- Understand the code you submit (have LLM explain it to you)
- Be able to explain your implementation choices
- Demonstrate that the code works correctly through testing and verification

1. **Write a Fortran program** to simulate $N$ particles using the leapfrog integration method:
   - Initialize particles randomly in a 2D domain (e.g., $[-1, 1] \times [-1, 1]$)
   - Use random masses $m_i \in [0.1, 2.0]$ and random velocities
   - For each time step:
     - Calculate forces on all particles (parallelize this with OpenMP)
     - Update velocities: $\vec{v}_i^{n+1/2} = \vec{v}_i^{n-1/2} + \vec{a}_i^n \Delta t$
     - Update positions: $\vec{r}_i^{n+1} = \vec{r}_i^n + \vec{v}_i^{n+1/2} \Delta t$
   - Add a small softening parameter $\epsilon = 0.01$ to avoid singularities: $r_{ij} \to \sqrt{r_{ij}^2 + \epsilon^2}$
   - Output particle positions periodically for visualization

2. **Run strong scaling tests:**
   - Use a fixed number of particles (e.g., $N = 2000$) and fixed number of time steps (e.g., 1000 steps)
   - Run with different numbers of threads: 1, 2, 4, 8, and up to 16 (or as many cores as available on your system)
   - Measure and record the total computation time (exclude I/O)

3. **Plot and analyze results:**
   - Plot speedup vs. number of threads: $S_p = T_1 / T_p$
   - Plot parallel efficiency vs. number of threads: $E_p = S_p / p$
   - Compare to ideal speedup (linear scaling)

4. **Analyze results in terms of Amdahl's Law:**
   $$
   S_p = \frac{1}{(1 - f) + \frac{f}{p}}
   $$
   where $f$ is the parallelizable fraction and $p$ is the number of threads.
   - Estimate the serial fraction $(1-f)$ from your measurements
   - Discuss why you see the observed scaling behavior
   - Identify where diminishing returns begin

5. **Visualization:**
   - Create scatter plots showing particle positions at different times
   - Animate the particle positions to verify physical behavior
   
6. **Verification and Validation:**
   - Verify that total energy (kinetic + potential) is approximately conserved over time
   - Check that particles behave as expected (e.g., clustering, orbiting)
   - For N=2 (optional): Compare to the analytic two-body solution as a validation check



**Deliverables (Total: 50 points):**

Submit a single PDF report containing all items below, plus your source code files and animations. Plots are to be included in the PDF report with appropriate captions and text callouts. All electronic submissions must be in a single ZIP file named `YourLastName_Assignment4.zip` and placed in your `username_config` directory on the `ppmstar.org` hub by **Monday, Dec 8, 10am**.

1. **Fortran source code with OpenMP directives** [15 points]
   - Well-commented code showing understanding
   - Include compilation instructions

2. **Problem design and simulation results** [15 points]
   - Design, define, and describe a meaningful (toy) problem application, e.g., two galaxies merging, planetary disk formation, or star cluster dynamics
   - Present simulation results with appropriate visualizations (plots/animations)
   - Explain the physical setup and initial conditions

3. **Verification and validation** [5 points]
   - Describe your testing approach
   - Show energy conservation plots or other validation metrics
   - Discuss any discrepancies and their causes

4. **Scaling analysis plots** [5 points]
   - Plot speedup vs. number of threads
   - Plot parallel efficiency vs. number of threads
   - Include data table with timings

5. **Written analysis** [10 points] (1-2 pages)
   - Observed scaling behavior and comparison to ideal scaling
   - Comparison to Amdahl's Law predictions
   - Estimated parallel fraction $f$ from your data
   - Where and why parallel efficiency degrades
   - Lessons learned about using LLMs for scientific computing
