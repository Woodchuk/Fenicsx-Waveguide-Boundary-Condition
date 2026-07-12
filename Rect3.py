# Example to test multi-mode waveguide absorbing boundary condition
# for a simple rectangular waveguide with an obstruction that
# scatters from TE10 to TE20 mode.
#Dolfinx 0.9.0, PETSC3.24.1
#import pdb
import sys
import numpy as np
from mpi4py import MPI as M
from petsc4py import PETSc as P
import gmsh
import ufl as U
import basix.ufl
import dolfinx
from dolfinx.io import gmshio
from dolfinx.fem import petsc
from dolfinx import mesh as msh
from dolfinx import fem
from dolfinx import io
import scifem
import time

eta0 = 376.730 # free space wave impedance

class ModesTE:
    def __init__(self, beta, k, a, b, m, n):
        self.beta = beta
        self.k = k
        self.a = a
        self.b = b
        self.m = m
        self.n = n
    def eval_H(self, x):
        if((self.m != 0) and (self.n != 0)):
            B = np.sqrt(4.0 / (self.a * self.b))
        else:
            B = np.sqrt(2.0 / (self.a * self.b))
        hx = B * np.sin((np.pi * self.m / self.a) * x[0]) * np.cos((np.pi * self.n / self.b) * x[1])
        hy = B * np.cos((np.pi * self.m / self.a) * x[0]) * np.sin((np.pi * self.n / self.b) * x[1])
        hz = np.full_like(hx, 0.0+0j, dtype=np.complex128)
        return(hx, hy, hz)
    def eval_E(self, x):
        ZTE = eta0 * self.k / self.beta
        if((self.m != 0) and (self.n != 0)):
            B = np.sqrt(self.n * self.m * 4.0 / (ZTE * self.a * self.b))
        elif self.m == 0:
            B = np.sqrt(self.n * 2.0 / (ZTE * self.a * self.b))
        else:
            B = np.sqrt(self.m * 2.0 / (ZTE * self.a * self.b))
        ey = -ZTE * B * np.sin((np.pi * self.m / self.a) * x[0]) * np.cos((np.pi * self.n / self.b) * x[1])
        ex = ZTE * B * np.cos((np.pi * self.m / self.a) * x[0]) * np.sin((np.pi * self.n / self.b) * x[1])
        ez = np.full_like(hx, 0.0+0j, dtype=np.complex128)
        return(ex, ey, ez)

t_start = time.perf_counter()
eps = 1.0e-4
a = 22.86 #WG width
b = 10.16 #WG height
l = 50.8 # WG length
posx = a/3
posz = l/2
rad = 1.0
f = 16.5 #frequency of operation GHz
c = 300.0 #speed of light
#lm = 0.565
lm = 1.2
mode = 0 #Set to 0 for incident TE10 mode or to 1 for the TE20 mode (the only two modes considered at this point).

comm = M.COMM_WORLD
mpiRank = comm.rank
mpiSize = comm.size
print("MPI rank = {0}, MPI size = {1}.".format(mpiRank, mpiSize))
modelRank = 0 # where GMSH runs
k0 = 2.0 * np.pi * f / c #wavenumber wrt frequency

if mpiRank == modelRank:
    WithObstruction = None
    while WithObstruction is None:
        try:
            print("Input 1 for inductive post, 0 for waveguide only", flush=True)
            WithObstruction = int(input(":"))
        except ValueError:
            print("Invalid entry, try again.", flush=True)
    if WithObstruction == 0:
        print("*** Waveguide problem only.", flush=True)
    else:
        print("*** With inductive post obstruction", flush=True)

    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 1)
    gmsh.model.add('Waveguide')
    if(WithObstruction != 0):
        gmsh.model.occ.addBox(0, 0, 0, a, b, l, 1)
        gmsh.model.occ.addCylinder(posx, 0, posz, 0, b, 0, rad, 2, np.pi * 2.0)
        gmsh.model.occ.addCylinder(posx/2, 0, posz, 0, b, 0, rad, 20, np.pi * 2.0)
        gmsh.model.occ.cut([(3,1)], [(3,2),(3,20)], 3, removeObject=True, removeTool=True)
    else:
        gmsh.model.occ.addBox(0, 0, 0, a, b, l, 3)

    gmsh.model.occ.synchronize()
    pt = gmsh.model.getEntities(dim=0)
    gmsh.model.mesh.setSize(pt, lm)

    gmsh.option.setNumber('Mesh.MeshSizeMin', 0.01)
    gmsh.option.setNumber('Mesh.MeshSizeMax', 5.2)
    gmsh.option.setNumber('Mesh.Algorithm', 6) #1=Mesh Adapt, 2=Auto, 3=Initial mesh only, 5=Delaunay, 6=Frontal-Delaunay
    gmsh.option.setNumber('Mesh.MinimumCirclePoints', 30)
    gmsh.option.setNumber('Mesh.CharacteristicLengthFromCurvature', 1)
    gmsh.option.setNumber('Mesh.Tetrahedra', 0)
    OUT = []
    IN = []
    PEC = []
    bb = gmsh.model.getEntities(dim=3)
    pt = gmsh.model.getBoundary(bb, combined=True, oriented=False, recursive=False)
    for bnd in pt:
        CoM = gmsh.model.occ.getCenterOfMass(bnd[0], bnd[1])
        if np.abs(CoM[2]) < eps:
            IN.append(bnd[1])
        elif np.abs(CoM[2] - l) < eps:
            OUT.append(bnd[1])
        else:
            PEC.append(bnd[1])

    gmsh.model.addPhysicalGroup(3, [3], 1) #WG
    gmsh.model.setPhysicalName(3, 1, "Waveguide")
    gmsh.model.addPhysicalGroup(2, PEC, 1)
    gmsh.model.setPhysicalName(2, 1, "PEC")
    gmsh.model.addPhysicalGroup(2, IN, 2)
    gmsh.model.setPhysicalName(2, 2, "INPORT")
    gmsh.model.addPhysicalGroup(2, OUT, 3)
    gmsh.model.setPhysicalName(2, 3, "OUTPORT")

    gmsh.model.mesh.generate(3)
    gmsh.fltk.initialize()
    gmsh.fltk.run()

mesh, ct, fm = gmshio.model_to_mesh(gmsh.model, comm, modelRank, gdim=3)
if mpiRank == modelRank:
    gmsh.finalize()

mesh.topology.create_connectivity(mesh.topology.dim-1, mesh.topology.dim)
exterior_facets=msh.exterior_facet_indices(mesh.topology)
#Real function space to be used on surface tags 2 and 3 for mode 1
Z1 = scifem.create_real_functionspace(mesh, value_shape=(4,))
z1u, z2u, z3u, z4u = U.TrialFunction(Z1)
z1v, z2v, z3v, z4v  = U.TestFunction(Z1)
#Internal E field solution space
elem = basix.ufl.element('N1curl', mesh.basix_cell(), degree=2)
V = fem.functionspace(mesh, elem)
u = U.TrialFunction(V)
v = U.TestFunction(V)
# The integration domain over the input and output ports (boundary tags 2 and 3)
ds2 = U.Measure("ds", domain=mesh, subdomain_data=fm, subdomain_id=2)
ds3 = U.Measure("ds", domain=mesh, subdomain_data=fm, subdomain_id=3)
# Dirichlet BCs on boundary tag 1 (The metallic PEC boundary)
facets = fm.find(1)
ubc = fem.Function(V)
ubc.interpolate(lambda x: np.array([0*x[0], 0*x[1], 0*x[2]], dtype=np.complex128))
dofs = fem.locate_dofs_topological(V, mesh.topology.dim-1, facets)
bc = fem.dirichletbc(ubc, dofs)
n = U.FacetNormal(mesh)
# Generate the mode function on input and output boundaries for mode 2
kz2 = np.sqrt(k0 * k0 - (2.0 * np.pi / a)**2)
f = ModesTE(kz2, k0, a, b, 2, 0)
# Build boundary mode vector for outgoing waves
hh = fem.Function(V, dtype=np.complex128)
hh.interpolate(f.eval_H)
# Generate the mode function on input and output boundaries for mode 1
kz = np.sqrt(k0 * k0 - (np.pi / a)**2)
f = ModesTE(kz, k0, a, b, 1, 0)
# Build boundary mode vector for outgoing waves
gh = fem.Function(V, dtype=np.complex128)
gh.interpolate(f.eval_H)
# Build rhs over boundary tagged "2" (The source vector)
f = ModesTE(kz, k0, a, b, mode+1, 0)
uh = fem.Function(V, dtype=np.complex128)
uh.interpolate(f.eval_H)
finc = 2.0j * k0 * eta0 * U.inner(U.cross(n, uh), v) * ds2
uh.name = "H_inc"

# Weak form. Need areas over the input and output ports in order to normalize mode coefficients
Area1 = mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(n, n) * ds2)), op=M.SUM)
Area2 = mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(n, n) * ds3)), op=M.SUM)
print("Area 1 = {0}, Area 2 = {1}".format(Area1, Area2))
#print(Area1, Area2)
zero = fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
L00 = (U.inner(U.curl(u), U.curl(v)) - k0 * k0 * U.inner(u, v)) * U.dx
L10 = -U.inner(U.dot(U.cross(u, gh), n), z1v) * ds2 - U.inner(U.dot(U.cross(u, gh), n), z2v) * ds3 -\
        U.inner(U.dot(U.cross(u, hh), n), z3v) * ds2 - U.inner(U.dot(U.cross(u, hh), n), z4v) * ds3
               
L01 = 1j * kz * U.inner(z1u, U.dot(U.cross(v, gh), n)) * ds2 + 1j * kz * U.inner(z2u, U.dot(U.cross(v, gh), n)) * ds3 + \
        1j * kz2 * U.inner(z3u, U.dot(U.cross(v, hh), n)) * ds2 + 1j * kz2 * U.inner(z4u, U.dot(U.cross(v, hh), n)) * ds3
                
L11 = U.inner(z1u,z1v)/ Area1 * ds2 + U.inner(z2u,z2v)  / Area2 * ds3 +\
        U.inner(z3u,z3v)/ Area1 * ds2 + U.inner(z4u,z4v)  / Area2 * ds3
L = fem.form([[L00, L01],[L10, L11]])
b0 = finc
b1 = U.inner(zero, (z1v + z3v))*ds2 + U.inner(zero,(z2v + z4v))*ds3
#b1 = U.inner(zero, z1v)*ds2 + U.inner(zero,z2v)*ds3
b_c = fem.form([b0, b1])
num_dofs_local = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
num_dofs_global = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
print(f"Number of dofs (owned) by rank {mpiRank}: {num_dofs_local}")
if mpiRank == modelRank:
    print(f"Number of dofs global: {num_dofs_global}")
# Build global FE matrix augmented with wave output boundary conditions.
A = petsc.assemble_matrix_block(L, bcs=[bc])
A.assemble()

# Build right hand side vectors
main_assembly = False
bb = petsc.assemble_vector_block(b_c, L, bcs=[bc])

#print(A.getInfo())
#print(A.getSizes())

#print(b.getSizes())

petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
#        "pc_factor_nonzeros_along_diagonal": 1e-8,
        "ksp_error_if_not_converged": True,
        "ksp_monitor": None }
opts = P.Options()
for key, value in petsc_options.items():
    opts[key] = value

solver = P.KSP().create(mesh.comm)
solver.setOperators(A)
solver.setFromOptions()
#print("*** Start LU fact ***")
solver.setUp()
#print("*** LU fact done ***")

# Add functionality for using mode function to define RHS vector (set to zero here).
ua = fem.Function(V)
from dolfinx.cpp.la.petsc import scatter_local_vectors, get_local_vectors
maps = [(V.dofmap.index_map, V.dofmap.index_map_bs), (Z1.dofmap.index_map, Z1.dofmap.index_map_bs)]
b_local = get_local_vectors(bb, maps)
b_local[1][:] = 0.0
scatter_local_vectors(bb, b_local, maps)
bb.ghostUpdate(addv=P.InsertMode.INSERT, mode=P.ScatterMode.FORWARD)

# The augmented solution vector
xh = petsc.create_vector_block(b_c)

#Solve!
solver.solve(bb, xh)
xh.ghostUpdate(addv=P.InsertMode.INSERT, mode=P.ScatterMode.FORWARD)

#Extract internal field solution vector from augmented solution
sol = fem.Function(V, name="Main Solution")
x_local = get_local_vectors(xh, maps)
sol.x.array[: len(x_local[0])] = x_local[0]
print(len(x_local[0]), len(x_local[1]))
Zm = k0 * eta0 / kz
Zm2 = k0 * eta0 / kz2
if mode == 0:
    Za = Zm
else:
    Za = Zm2
P1 = mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(uh, uh) * ds2)) * Za / 2.0 , op=M.SUM)
P2 = mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(sol, U.cross(n,U.curl(sol))) * ds2)) / (2j * k0 * eta0)  , op=M.SUM)
P3 = -mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(sol, U.cross(n,U.curl(sol))) * ds3)) / (2j * k0 * eta0)  , op=M.SUM)
# Print out the mode function values (the augmented vector elements)
if mpiRank == 0:
    labels = (("Mode 1, port1", Zm), ("Mode 1 port 2", Zm), ("Mode 2 port 1", Zm2), ("Mode 2 port 2", Zm2))
    PP = 0.0
    for ii, coef in enumerate(x_local[1]):
       print(labels[ii][0] + str(-coef/labels[ii][1]) + " " + str(np.abs(coef)**2/(labels[ii][1] * labels[2*mode][1])))
       if ii == 2*mode:
           PP = PP + np.abs(coef + labels[ii][1]) ** 2 / labels[ii][1]
           print("Mode 1 pwr refl. pwr = " + str(np.abs(coef + labels[ii][1]) ** 2 / (labels[ii][1] * labels[2*mode][1])))
       else:
           PP = PP + np.abs(coef)**2 / labels[ii][1]
    print("Power at boundary= {0}, Total power = {1}.".format(PP/2, P1))
    print("Power Balance = " + str(PP/2.0-P1))
sol.x.scatter_forward()

#Plot field solution
Vw = basix.ufl.element('DG', mesh.basix_cell(), 0, shape=(mesh.geometry.dim, ))
W = fem.functionspace(mesh, Vw)
Et = fem.Function(W)
Et.interpolate(sol)
Et.name = "ElectricField"
with io.XDMFFile(mesh.comm, "Efield.xdmf", "w") as xx:
    xx.write_mesh(mesh)
    xx.write_function(Et)

# Print out time steps as movie
with io.XDMFFile(mesh.comm, "Movie.xdmf", "w") as xx:
    xx.write_mesh(mesh)
    for t1 in range(50):
        Et.interpolate(sol)
        Et.x.petsc_vec.array = Et.x.petsc_vec.array * np.exp(1j * np.pi * t1 /25.0)
        xx.write_function(Et, t1)
#Verify power balance
if mpiRank == 0:
    print("Zm = "+str(Zm) + " Zm2 = " + str(Zm2))
    print("Pin = "+str(P1) + "Pref = " + str(P1-P2) + "P transmitted = " + str(P3))

def E_exact(x):
    beta = np.sqrt(k0 * k0 - ((mode+1) * np.pi / a)**2)
    Z = k0 * eta0 / beta
    C = np.sqrt(2.0 / a * b)
    ey = -C * Z * np.sin(x[0] * (mode+1) * np.pi / a) * np.exp(-1j * beta * x[2])
    ex = np.full_like(ey, 0, dtype=np.complex128)
    ez = np.full_like(ey, 0, dtype=np.complex128)
    return(ex, ey, ez)

Er = fem.Function(V)
Er.interpolate(E_exact)
E_norm = np.sqrt(mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(Er, Er)*U.dx)), op=M.SUM)) / Za
sol_norm = np.sqrt(mesh.comm.allreduce(fem.assemble_scalar(fem.form(U.inner(sol, sol)*U.dx)), op=M.SUM)) / Za
error = U.inner(Er/E_norm-sol/sol_norm, Er/E_norm-sol/sol_norm) * U.dx
print("L2 error = {0}".format(np.sqrt(mesh.comm.allreduce(fem.assemble_scalar(fem.form(error)), op=M.SUM)) /(E_norm * sol_norm)))
Et.interpolate(Er)
Et.name = "ElectricField"
with io.XDMFFile(mesh.comm, "Efield_exact.xdmf", "w") as xx:
    xx.write_mesh(mesh)
    xx.write_function(Et)

t_stop = time.perf_counter()
print("Run time on Node {0} = {1}".format(mpiRank, t_stop-t_start))
sys.exit(0)

