import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.stats import truncnorm

repeat_times = 10
data_type = np.float64
input_size = 3      
beta1 =  1
beta2 = 1e3
 

def generate_test_data(num_points, data_type):
 
    x = np.linspace(-1, 1, num_points)
    y = np.linspace(-1, 1, num_points)
    z = np.linspace(-1, 1, num_points)
    xx, yy, zz = np.meshgrid(x, y, z)
    
    return np.hstack([xx.reshape(-1,1), yy.reshape(-1,1),  zz.reshape(-1,1)]).astype(data_type)



def model_output(x, random_W, random_b):
 
    hidden = np.dot(x, random_W) + random_b
    model_output = np.tanh(hidden)

    return model_output

def compute_1d(x, random_W, random_b, dimension1):

    hidden = np.dot(x, random_W) + random_b
    sigma_d1 =(1- np.tanh(hidden)**2)*random_W[dimension1,:]  

    return sigma_d1


def compute_2d(x, random_W, random_b, dimension1, dimension2):
 
    hidden = np.dot(x, random_W) + random_b
    sigma_d2 = -2*np.tanh(hidden)*(1- np.tanh(hidden)**2)*random_W[dimension1,:]*random_W[dimension2,:]  
    return sigma_d2


 
def sphere_level_set(X, radius):
 
    return np.sum(X**2, axis=1) - radius**2

 
def generate_domain_data(num_points, radius, data_type):
 
    X = np.random.uniform(
        -1.0, 1.0,
        size=(num_points, 3)
    )

    inside = sphere_level_set(X, radius) <= 0

    domain_in = X[inside]
    domain_out = X[~inside]

    return (
        domain_in.astype(data_type),
        domain_out.astype(data_type)
    )

 
def generate_data_boundary(num_points, data_type):
 
    counts = np.full(6, num_points // 6, dtype=int)
    counts[:num_points % 6] += 1

    boundary_parts = []

    face_info = [
        (2,  1.0),
        (2, -1.0),
        (1,  1.0),
        (1, -1.0),
        (0,  1.0),
        (0, -1.0)
    ]

    for n, (axis, value) in zip(counts, face_info):
        points = np.random.uniform(
            -1.0, 1.0,
            size=(n, 3)
        )
        points[:, axis] = value
        boundary_parts.append(points)

    boundary = np.vstack(boundary_parts)

    return boundary.astype(data_type)

 
def generate_data_interface(num_points, radius, data_type):
 
    cos_theta = np.random.uniform(-1.0, 1.0, num_points)
    psi = np.random.uniform(0.0, 2.0 * np.pi, num_points)

    sin_theta = np.sqrt(1.0 - cos_theta**2)

    normal = np.column_stack((
        sin_theta * np.cos(psi),
        sin_theta * np.sin(psi),
        cos_theta
    ))

    interface = radius * normal

    return (
        interface.astype(data_type),
        normal.astype(data_type)
    )
 

def u_exact_solution(X, radius):
 
    X = np.asarray(X)

    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]

    inside = sphere_level_set(X, radius) <= 0
    u = np.empty(X.shape[0], dtype=float)
    u[inside] = ( 5.0 * np.exp(  x[inside]**2   + y[inside]**2  + z[inside]**2  )  + 20.0 )
    u[~inside] = 10.0 * (  x[~inside] + y[~inside]   + z[~inside]  )
    return u

def u_predicted_solution(X, radius, random_W1, random_b1, random_W2, random_b2, coefficient):

    X = np.asarray(X)
    inside = sphere_level_set(X, radius) <= 0
    u = np.empty(X.shape[0], dtype=float)
    u[inside]  = np.matmul(model_output(X[inside, :], random_W1, random_b1), coefficient[:random_W1.shape[1]]).reshape(-1,) 
    u[~inside]  = np.matmul(model_output(X[~inside, :], random_W2, random_b2) ,coefficient[random_W1.shape[1]:]).reshape(-1,) 
 
    return u


def Generate_matrix_related(data_in, data_out, data_boundary, data_interface, data_interface_normal, 
                            random_W1, random_b1, random_W2, random_b2, beta1, beta2, data_type):

    A11 = -beta1*( compute_2d(data_in, random_W1, random_b1, 0, 0) + compute_2d(data_in, random_W1, random_b1, 1, 1) + compute_2d(data_in, random_W1, random_b1, 2, 2))
    A12 = np.zeros((data_in.shape[0], random_W2.shape[1]), dtype=data_type)

    A21 = np.zeros((data_out.shape[0], random_W1.shape[1]), dtype=data_type)
    A22 = -beta2*( compute_2d(data_out, random_W2, random_b2, 0, 0) + compute_2d(data_out, random_W2, random_b2, 1, 1)+ compute_2d(data_out, random_W2, random_b2, 2, 2)) 

    A31 = -beta1*( compute_1d(data_interface, random_W1, random_b1, 0)*data_interface_normal[:,0][:, np.newaxis] 
                    + compute_1d(data_interface, random_W1, random_b1, 1)*data_interface_normal[:,1][:, np.newaxis]
                    + compute_1d(data_interface, random_W1, random_b1, 2)*data_interface_normal[:,2][:, np.newaxis])
    A32 = beta2*( compute_1d(data_interface, random_W2, random_b2, 0)*data_interface_normal[:,0][:, np.newaxis] +
                    compute_1d(data_interface, random_W2, random_b2, 1)*data_interface_normal[:,1][:, np.newaxis]
                   + compute_1d(data_interface, random_W2, random_b2, 2)*data_interface_normal[:,2][:, np.newaxis])
    A41 = -model_output(data_interface, random_W1, random_b1)
    A42 =  model_output(data_interface, random_W2,random_b2)

    A51 = np.zeros((data_boundary.shape[0], random_W1.shape[1]), dtype=data_type)
    A52 = model_output(data_boundary, random_W2, random_b2)

    return A11, A12, A21, A22, A31, A32, A41, A42, A51, A52

def Generate_rhs_related(data_in, data_out, data_boundary, data_interface, data_interface_normal,  beta1, beta2, radius, data_type):
    r2 = data_in[:,0]**2 + data_in[:,1]**2 + data_in[:,2]**2
    r =  data_in[:,0] + data_in[:,1] + data_in[:,2]
    expr2 =  np.exp(r2)
    b1 = -beta1*(30+ 20*r2 )*expr2

    b2 = np.zeros((data_out.shape[0]), dtype=data_type)

    expr2 =  np.exp( data_interface[:,0]**2 + data_interface[:,1]**2 + data_interface[:,2]**2)

    a31 = -beta1*( 10 * data_interface[:,0] * expr2 *data_interface_normal[:,0] 
                    + 10* data_interface[:,1] * expr2 *data_interface_normal[:,1]
                    + 10* data_interface[:,2] * expr2 *data_interface_normal[:,2])
    a32 = beta2*( 10 *data_interface_normal[:,0]+ 10 *data_interface_normal[:,1]+ 10 *data_interface_normal[:,2])

    b3 = (a32 + a31).reshape(-1,)

    b4 = 10 * (data_interface[:,0] + data_interface[:,1] + data_interface[:,2] ) - 5* expr2 -20
    b5 = 10 * (data_boundary[:,0] + data_boundary[:,1] + data_boundary[:,2] )
    
    return b1, b2, b3, b4, b5



def Generate_loss_weights(beta1, beta2 ):
    num =  10
    alpha1 =   1/beta1 + 1 / np.max([beta1, beta2])
    alpha2 =   1/beta2 + 1 / np.max([beta1, beta2]) 
    alpha3 =   1/np.max([beta1, beta2])
    return alpha1, alpha2, alpha3,  num, num,  


num = 100
h = 2.0 / num
x_text = generate_test_data(num,  data_type)
radius = 0.75 
u_exact = u_exact_solution(x_text, radius).reshape(num,num, num) 


data_num = 10000   
l2_q_mean_dof = []
l2_q_max_dof =  []
l2_q_min_dof =  []
 

Q = np.sort([0.005*2**i for i in range(4,12)] )
print('*** Q=', Q, 'data_num=', data_num)
print('    data_num=', data_num)
for output_size in [510, 1020, 2040]:   
    print('output_size=', output_size)
    l2_q_mean = []
    l2_q_max =  []
    l2_q_min =  []
 
    for i, q in enumerate(Q): 
        l2_error = []
        cond_list = []
        low, high = -q, q
        for _ in range(repeat_times):
       
            random_W1 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
            random_b1 = truncnorm.rvs(low, high, size=output_size).astype(data_type)
            random_W2 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
            random_b2 = truncnorm.rvs(low, high, size=output_size).astype(data_type)

            data_in, data_out = generate_domain_data(data_num, radius, data_type)
            data_boundary = generate_data_boundary(int(data_num/2), data_type)
            data_interface, data_interface_normal = generate_data_interface(int(data_num/2), radius, data_type)


            A11, A12, A21, A22, A31, A32, A41, A42, A51, A52 = Generate_matrix_related(data_in, data_out, data_boundary, data_interface, data_interface_normal,
                                                                                        random_W1, random_b1, random_W2, random_b2, beta1, beta2, data_type)
            b1, b2, b3, b4, b5 = Generate_rhs_related(data_in, data_out, data_boundary, data_interface, data_interface_normal, beta1, beta2, radius, data_type)
            alpha1, alpha2, alpha3, alpha4, alpha5  = Generate_loss_weights(beta1, beta2)
          
            A = np.vstack([alpha1*np.hstack([A11, A12]), alpha2*np.hstack([A21, A22]), alpha3*np.hstack([A31, A32]), 
                        alpha4*np.hstack([A41, A42]),  alpha5*np.hstack([A51, A52]) ])

            rhs = np.hstack([alpha1*b1, alpha2*b2, alpha3*b3, alpha4*b4,  alpha5*b5]).reshape(-3)            
            c=scipy.linalg.lstsq(A, rhs, cond=np.finfo(np.float64).eps*1e2,  lapack_driver="gelsd")
            coefficient = c[0].reshape(-1,)
            cond_list.append(c[3].max() / c[3].min())  
    
    
            u_pre = u_predicted_solution(x_text, radius, random_W1, random_b1, random_W2, random_b2, coefficient).reshape(num,num,num) 
            L2_e = h**3 * np.sum((u_pre - u_exact)**2)
            l2_error.append(L2_e)
    

        l2_q_mean.append(np.mean(l2_error))
        l2_q_max.append(np.max(l2_error))
        l2_q_min.append(np.min(l2_error))

        print(beta1, beta2, q,  '&', "{:.2e}".format(np.mean(l2_error)))
    l2_q_mean_dof.append(l2_q_mean)
    l2_q_max_dof.append(l2_q_max)
    l2_q_min_dof.append(l2_q_min)
 

np.savetxt('zfig1_l2_q_mean_dof.txt', l2_q_mean_dof )
np.savetxt('zfig1_l2_q_max_dof.txt', l2_q_max_dof )
np.savetxt('zfig1_l2_q_min_dof.txt', l2_q_min_dof )
np.savetxt('zfig1_Q.txt', Q )

 
l2_m_mean = []
l2_m_max = []
l2_m_min = []
cond_m_mean = []
cond_m_max  = []
cond_m_min  = []
 
data_num = 10000
q = 10
low, high = -q, q
 

dof = np.array([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
print('*** dof=', dof)
print('    Q=',q, 'data_num=', data_num)
for i, output_size in enumerate(dof): 
    l2_error = []
    cond_list = []
    for _ in range(repeat_times):
     
        random_W1 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
        random_b1 = truncnorm.rvs(low, high, size=output_size).astype(data_type)
        random_W2 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
        random_b2 = truncnorm.rvs(low, high, size=output_size).astype(data_type)

        data_in, data_out = generate_domain_data(data_num, radius, data_type)
        data_boundary = generate_data_boundary(int(data_num/2), data_type)
        data_interface, data_interface_normal = generate_data_interface(int(data_num/2), radius, data_type)


        A11, A12, A21, A22, A31, A32, A41, A42, A51, A52 = Generate_matrix_related(data_in, data_out, data_boundary, data_interface, data_interface_normal,
                                                                                    random_W1, random_b1, random_W2, random_b2, beta1, beta2, data_type)
        b1, b2, b3, b4, b5 = Generate_rhs_related(data_in, data_out, data_boundary, data_interface, data_interface_normal, beta1, beta2, radius, data_type)

        alpha1, alpha2, alpha3, alpha4, alpha5  = Generate_loss_weights(beta1, beta2)
        

        A = np.vstack([alpha1*np.hstack([A11, A12]), alpha2*np.hstack([A21, A22]), alpha3*np.hstack([A31, A32]), 
                    alpha4*np.hstack([A41, A42]),  alpha5*np.hstack([A51, A52]) ])
        rhs = np.hstack([alpha1*b1, alpha2*b2, alpha3*b3, alpha4*b4,  alpha5*b5]).reshape(-3)            
        c=scipy.linalg.lstsq(A, rhs, cond=np.finfo(np.float64).eps*1e2,  lapack_driver="gelsd")
        coefficient = c[0].reshape(-1,)
        cond_list.append(c[3].max() / c[3].min())   
 
        u_pre = u_predicted_solution(x_text, radius, random_W1, random_b1, random_W2, random_b2, coefficient).reshape(num,num,num) 
        L2_e = h**3 * np.sum((u_pre - u_exact)**2)
        l2_error.append(L2_e)
 
    l2_m_mean.append(np.mean(l2_error))
    l2_m_max.append(np.max(l2_error))
    l2_m_min.append(np.min(l2_error))
    cond_m_mean.append(np.mean(cond_list))
    cond_m_max.append(np.max(cond_list))
    cond_m_min.append(np.min(cond_list))

    print(beta1, beta2, output_size*2,  '&',
         "{:.2e}".format(np.mean(l2_error)), '&',
         'cond=', "{:.2e}".format(np.mean(cond_list)))


np.savetxt('zfig1_l2_m_mean.txt', l2_m_mean )
np.savetxt('zfig1_l2_m_max.txt', l2_m_max )
np.savetxt('zfig1_l2_m_min.txt', l2_m_min )
np.savetxt('zfig1_cond_m_mean.txt', cond_m_mean )
np.savetxt('zfig1_cond_m_max.txt', cond_m_max )
np.savetxt('zfig1_cond_m_min.txt', cond_m_min )
np.savetxt('zfig1_dof.txt', dof )
 
 


l2_n_dof_mean = []
l2_n_dof_max = []
l2_n_dof_min = []
 
q = 10
low, high = -q, q

N = [800*int(1.35**i) for i in range(2,11)]
print('*** N =', N, )
print('dof=', dof, 'Q=',q)
for output_size in [510, 1020, 2040]:   
    print('output_size=', output_size)
    for i, data_num in enumerate(N): 
        l2_error = []
        cond_list = []

        for _ in range(repeat_times):  
                random_W1 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
                random_b1 = truncnorm.rvs(low, high, size=output_size).astype(data_type)
                random_W2 = truncnorm.rvs(low, high, size=(input_size, output_size)).astype(data_type)
                random_b2 = truncnorm.rvs(low, high, size=output_size).astype(data_type)

                data_in, data_out = generate_domain_data(data_num, radius, data_type)
                data_boundary = generate_data_boundary(int(data_num/2),  data_type)
                data_interface, data_interface_normal = generate_data_interface(int(data_num/2), radius, data_type)


                A11, A12, A21, A22, A31, A32, A41, A42, A51, A52 = Generate_matrix_related(data_in, data_out, data_boundary, data_interface, data_interface_normal,
                                                                                            random_W1, random_b1, random_W2, random_b2, beta1, beta2, data_type)
                b1, b2, b3, b4, b5 = Generate_rhs_related(data_in, data_out, data_boundary, data_interface, data_interface_normal, beta1, beta2, radius, data_type)
                alpha1, alpha2, alpha3, alpha4, alpha5  = Generate_loss_weights(beta1, beta2)
            
                A = np.vstack([alpha1*np.hstack([A11, A12]), alpha2*np.hstack([A21, A22]), alpha3*np.hstack([A31, A32]), 
                            alpha4*np.hstack([A41, A42]),  alpha5*np.hstack([A51, A52]) ])
                rhs = np.hstack([alpha1*b1, alpha2*b2, alpha3*b3, alpha4*b4,  alpha5*b5]).reshape(-3)            
                c=scipy.linalg.lstsq(A, rhs, cond=np.finfo(np.float64).eps*1e2,  lapack_driver="gelsd")
                coefficient = c[0].reshape(-1,)
                cond_list.append(c[3].max() / c[3].min())  

                u_pre = u_predicted_solution(x_text, radius, random_W1, random_b1, random_W2, random_b2, coefficient).reshape(num,num,num) 
                L2_e = h**3 * np.sum((u_pre - u_exact)**2)
                l2_error.append(L2_e)
    
        l2_n_dof_mean.append(np.mean(l2_error))
        l2_n_dof_max.append(np.max(l2_error))
        l2_n_dof_min.append(np.min(l2_error))
       
        print(beta1, beta2, data_num*2,  '&', "{:.2e}".format(np.mean(l2_error)))


np.savetxt('zfig1_l2_n_mean.txt', l2_n_dof_mean )
np.savetxt('zfig1_l2_n_max.txt', l2_n_dof_max )
np.savetxt('zfig1_l2_n_min.txt', l2_n_dof_min )
np.savetxt('zfig1_N.txt', N )
 

  