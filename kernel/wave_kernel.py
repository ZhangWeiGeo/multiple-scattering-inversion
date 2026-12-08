# Generated from the CUDA source wave_kernel.cu  (2-D / 1-D kernels only; 3-D kernels removed)
wave_kernel = '''
__constant__ const float pi =3.141526;
__constant__ const float pai=3.141526;
__constant__ const float share_zero=0;


extern "C" __global__ void add_source_signal_kernel_2D(
    float* p2,              
    const int* sx_arr,      
    const int* sz_arr,      
    const float* signal,                 
    int nx,                 
    int nz,                 
    int ns,
    int accumulation                  
)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < ns)
    {
        int iz     = sz_arr[idx];
        int ix     = sx_arr[idx];
        int index  = iz * nx + ix;
        
        if(accumulation)
        {
            atomicAdd(&p2[index], signal[idx]);
        }
        else
        {
            p2[index] = signal[idx];
        }
    }
}

extern "C" __global__ void cuda_mul_a_b_to_c_1D(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * ( forward_p[idx] * backward_p[idx] );
    }
}

extern "C" __global__ void cuda_add_a_b_to_c_1D(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * ( forward_p[idx] + backward_p[idx] );
    }
}

extern "C" __global__ void cuda_sub_a_b_to_c_1D(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * ( forward_p[idx] - backward_p[idx] );
    }
}

extern "C" __global__ void cuda_div_a_b_to_c_1D(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        if(backward_p[idx]!=0)
            output[idx] = 1.0f * ( forward_p[idx] / backward_p[idx] );
        else
            output[idx] = 0.0;
    }
}


extern "C" __global__ void cuda_mul_a_b_to_c_1D_add(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        ///You need to set the zero at out of loop in the main code;
        output[idx] += 1.0f * ( forward_p[idx] * backward_p[idx] );
    }
}

extern "C" __global__ void cuda_add_a_b_to_c_1D_add(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        ///You need to set the zero at out of loop in the main code;
        output[idx] += 1.0f * ( forward_p[idx] + backward_p[idx] );
    }
}

extern "C" __global__ void cuda_sub_a_b_to_c_1D_add(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        ///You need to set the zero at out of loop in the main code;
        output[idx] += 1.0f * ( forward_p[idx] - backward_p[idx] );
    }
}

extern "C" __global__ void cuda_div_a_b_to_c_1D_add(float *forward_p, float *backward_p, float *output, int nx)
{
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        ///You need to set the zero at out of loop in the main code;
        if(backward_p[idx]!=0)
            output[idx] += 1.0f * ( forward_p[idx] / backward_p[idx] );
        else
            output[idx] = 0.0;
    }
}


extern "C" __global__ void acoustic_poynting_global_2D(
    float* p, float* vx, float* vz, 
    float* px, float* pz, 
    int dimx, int dimz, 
    int radius1, int radius3) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;


    int in_idx;
    int ou_idx;


    // Make sure the indices are within valid bounds, avoiding boundary issues
    if ((ix < dimx - 2 * radius1) && (iz < dimz - 2 * radius3)) 
    {

        ix = ix + radius1;
       
        iz = iz + radius3;

        ou_idx = iz * dimx + ix;

        float sumx = 0.0f, sumz = 0.0f;

        //#pragma unroll
        for (int i = -radius1; i <= radius1; i++) 
        {
           
                for (int k = -radius3; k <= radius3; k++) 
                {
                    // Compute input index with proper strides in all 3 dimensions
                    in_idx = ou_idx + k * dimx + i;

                    // Correct Poynting vector component calculations
                    sumx = sumx + p[in_idx] * vx[in_idx];  // Poynting vector in x-direction
                    
                    sumz = sumz + p[in_idx] * vz[in_idx];  // Poynting vector in z-direction
                }
            
        }

        // Store the results with a scaling factor of -1
        px[ou_idx] = -1.0f * sumx;

        pz[ou_idx] = -1.0f * sumz;
    }
}



extern "C" __global__ void cuda_cal_amp_time_abs_2D(float* p3, float* ex_amp_d, float* ex_time_d, int nx, int nz, int it) 
{

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;


    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        if ( fabs(p3[idx]) >= fabs(ex_amp_d[idx]) ) 
        {
            ex_amp_d[idx]  = p3[idx];
            ex_time_d[idx] = (float)it;
        }
    }
}



extern "C" __global__ void cuda_cal_amp_time_2D(float* p3, float* ex_amp_d, float* ex_time_d, int nx, int nz, int it) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;


    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        if ( (p3[idx]) >= (ex_amp_d[idx]) ) 
        {
            ex_amp_d[idx]  = p3[idx];
            ex_time_d[idx] = (float)it;
        }
    }
}



extern "C" __global__ void cuda_get_array_at_time_2D(float* p3, float* ex_amp_d, float* ex_time_d, int nx, int nz, int it) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;


    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        if (ex_time_d[idx] == (float)it) 
        {
            ex_amp_d[idx] = p3[idx];
        }
    }
}



extern "C" __global__ void cuda_cal_amp_time_abs_1D(float* p3, float* ex_amp_d, float* ex_time_d, int nx, int it) 
{

    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    if (ix < nx) 
    {
        int idx = ix;

        if ( fabs(p3[idx]) >= fabs(ex_amp_d[idx]) ) 
        {
            ex_amp_d[idx]  = fabs(p3[idx]);
            ex_time_d[idx] = (float)it;
        }
    }
}



extern "C" __global__ void cuda_cal_amp_time_1D(float* p3, float* ex_amp_d, float* ex_time_d, int nx, int it) 
{

    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    if (ix < nx) 
    {
        int idx = ix;

        if ( (p3[idx]) >= (ex_amp_d[idx]) ) 
        {
            ex_amp_d[idx]  = p3[idx];
            ex_time_d[idx] = (float)it;
        }
    }
}



extern "C" __global__ void cuda_get_array_at_time_1D(float* input_d, float* output_d, float* ex_time_d, int nx, int it) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    if (ix < nx) 
    {
        int idx = ix;

        if (ex_time_d[idx] == (float)it) 
        {
            output_d[idx] = input_d[idx];
        }
    }
}



extern "C" __global__ void dt_2D(float *previous_arr, float *current_arr, float *output, int nx, int nz, float rep_dt) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        output[idx] = 1.0f * (current_arr[idx] - previous_arr[idx]) * rep_dt;
    }
}




extern "C" __global__ void dt_1D(float *previous_arr, float *current_arr, float *output, int nx, float rep_dt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * (current_arr[idx] - previous_arr[idx]) * rep_dt;
    }
}

extern "C" __global__ void cross_correlation_IC_2D_part(float *forward_p, float *backward_p, float *output, int nx, int nz, int bl, int bu, int nnx, int nnz)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iz < nz) 
    {
        int ou_idx  = iz * nx + ix;
        int in_idx = (iz + bu) * nnx + ix + bl;
        output[ou_idx] = 1.0f * ( forward_p[in_idx] * backward_p[in_idx] );
    }
}





extern "C" __global__ void cross_correlation_IC_1D(float *forward_p, float *backward_p, float *output, int nx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * ( forward_p[idx] * backward_p[idx] );
    }
}

extern "C" __global__ void cross_correlation_IC_2D(float *forward_p, float *backward_p, float *output, int nx, int nz)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        output[idx] = 1.0f * ( forward_p[idx] * backward_p[idx] );
    }
}

extern "C" __global__ void dtdt_2D(float *previous_arr, float *current_arr, float *further_arr, float *output, int nx, int nz, float rep_dtdt) 
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iz < nz) 
    {
        int idx = iz * nx + ix;

        output[idx] = 1.0f * (further_arr[idx] - 2.0*current_arr[idx] + previous_arr[idx]) * rep_dtdt;
    }
}




extern "C" __global__ void dtdt_1D(float *previous_arr, float *current_arr, float *further_arr, float *output, int nx, float rep_dtdt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx) 
    {
        output[idx] = 1.0f * (further_arr[idx] - 2.0*current_arr[idx] + previous_arr[idx]) * rep_dtdt;
    }
}



extern "C" __global__ void cuda_form_Toeplitz_matrix_2D(float *intput_d, float *output_d, int nx, int lt) 
{
    ///there is no flip the input in out of function
    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    int half_lt = int(lt/2);

    if ( ix < nx && iy < lt && iz < lt ) 
    {
        int ou_idx = iz * (nx * lt) + iy * nx + ix;  //output [lt, lt, nx]

        int iit    = iz - iy + half_lt;

        if ( iit >=0 && iit<lt )
        {
            int in_idx = ( iit ) * nx + ix; //intput_d  [lt, nx]
            output_d[ou_idx] = intput_d[in_idx];
        }   
        else 
        {
            output_d[ou_idx] = 0.0f; 
        } 
    }
}

// function output = conv_matrix(input,output)

//     nz=length(input);
// %    output=zeros(nz,nz);
//     for it = 1 : nz
//         for iz = 1 : nz
//             output(iz,it)=0.0;
//             in_idx=iz-it+1+floor(nz/2);
            
//             if in_idx <nz & in_idx >=1
//                 output(iz,it)=input(in_idx);
//             end
//         end
//     end
// end



////the final parameter is for accumulation
////the final parameter is for accumulation
extern "C" __global__ void acoustic_kichhoff_modeling_adjoint_source_ND(

       float *N_scattering_source,
       float *first_derivative_p,
       float *angle_ref_d,
       float *half_scattering_angle_d,
       int nx,

       float angle_start,
       float angle_interval,
       int angle_num,
       float angle_sigma,

       int angle_kirchhoff_modeling_bool,
       int accumulation
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {

        // Compute the half opening angle and angle scale
        float half_opening_angle12 = half_scattering_angle_d[in_idx12];

        // Reference value based on angle index
        float angle_scale = 0.0f;
        float ref = 0.0f;

        if(angle_kirchhoff_modeling_bool)
        {
            angle_scale = powf(cosf(1.0f * half_opening_angle12 * pi / 180.0f), 1.0f);//cos(\theta)

            // Determine the angle index
            int i_angle = int((half_opening_angle12 - angle_start) / angle_interval);
            if (i_angle >= 0 && i_angle < angle_num) 
            {
                ref = angle_ref_d[i_angle * nx + in_idx12];  // 3D reference lookup
            }
            else
            {
                ref = angle_ref_d[(angle_num-1) * nx + in_idx12];//default we will use the final or we do not simulate the data using large angle, that is we must remove the diving wave in the observed data from two-way equation
            }
        } 
        else
        {
            angle_scale = 1.0f;
            ref = angle_ref_d[in_idx12];
        }

        if(accumulation)
        {
            //N_scattering_source[in_idx12] += first_derivative_p[in_idx12] * angle_scale * ref; /// there is no scale, you can compute out of the kernel
            atomicAdd(&N_scattering_source[in_idx12], first_derivative_p[in_idx12] * angle_scale * ref);
        }
        else
        {
            N_scattering_source[in_idx12] = first_derivative_p[in_idx12] * angle_scale * ref;
        }
    }
}



////born_rel_vel = Delta v / v   = 2 * r( \thea ) * cos( \thea )^2 
extern "C" __global__ void acoustic_relative_vp_from_band_limited_angle_dependent_reflectivity_ND(

       float *output_d,
       float *born_rel_vel_d,
       float *angle_ref_d,
       float *half_scattering_angle_d,
       int nx,

       float angle_start,
       float angle_interval,
       int angle_num,
       float angle_sigma
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {

        // Compute the half opening angle and angle scale
        float half_opening_angle12 = half_scattering_angle_d[in_idx12];

        // Reference value based on angle index
        float angle_scale = 0.0f;
        float ref = 0.0f;

        
        angle_scale = powf(cosf(1.0f * half_opening_angle12 * pi / 180.0f), 2.0f);

        // Determine the angle index
        int i_angle = int((half_opening_angle12 - angle_start) / angle_interval);
        if (i_angle >= 0 && i_angle < angle_num) 
        {
            ref = angle_ref_d[i_angle * nx + in_idx12];
            output_d[in_idx12] = 2.0 * ref * angle_scale;
        }
        else
        {
            output_d[in_idx12] = born_rel_vel_d[in_idx12];
        }
    }
}

extern "C" __global__ void vector_normalized_2D(
    float *px_d,
    float *pz_d,
    float *normalized_px_d,
    float *normalized_pz_d,
    int nx,
    float epsilon
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nx)
    {
        float px = px_d[idx];
        float pz = pz_d[idx];

        // Compute vector magnitude with epsilon to avoid divide-by-zero
        float mag = sqrtf(px * px + pz * pz + epsilon);

        normalized_px_d[idx] = px / mag;
        normalized_pz_d[idx] = pz / mag;
    }
}

extern "C" __global__ void vector_to_angle_z_sin_2D(
    float *px_d,
    float *pz_d,
    float *angle_d,
    int     nx,
    float epsilon
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
            float norm        = sqrtf(px_d[in_idx12]*px_d[in_idx12] + pz_d[in_idx12]*pz_d[in_idx12]);
            float sin_theta=0.0f;

            if(norm!=0)
            {
                sin_theta   = px_d[in_idx12] / (norm + epsilon);
            }
            
            /////there is no  divide 2
            if ( fabsf(sin_theta) < 1.0f )
                angle_d[in_idx12]  = float(asinf(sin_theta) * 180.0f / pi);
            else
                angle_d[in_idx12]  = 0.0f;
    }
}

extern "C" __global__ void vector_to_angle_z_cos_2D(
    float *px_d,
    float *pz_d,
    float *angle_d,
    int     nx,
    float epsilon
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
            float norm        = sqrtf(px_d[in_idx12]*px_d[in_idx12] + pz_d[in_idx12]*pz_d[in_idx12]);
            float cos_theta=0.0f;

            if(norm!=0)
            {
                cos_theta   = pz_d[in_idx12] / (norm + epsilon);
            }
            
            /////there is no  divide 2
            if ( fabsf(cos_theta) < 1.0f )
                angle_d[in_idx12]  = float(acosf(cos_theta) * 180.0f / pi);
            else
                angle_d[in_idx12]  = 0.0f;
    }
}

extern "C" __global__ void vector_to_angle_z_tan_2D(
    float *px_d,
    float *pz_d,
    float *angle_d,
    int     nx,
    float epsilon
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
            float tan_theta=0.0f;

            if(pz_d[in_idx12]!=0)
            {
                tan_theta           = px_d[in_idx12] / pz_d[in_idx12];
                angle_d[in_idx12]   = float(atanf(tan_theta) * 180.0f / pi) ;
            }
            else
            {
                angle_d[in_idx12]   = 0.0f;
            }
    }
}


extern "C" __global__ void cuda_nan_inf_to_zero(
    float *input_arr_d,
    int nx
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
        float val = input_arr_d[in_idx12];

        // First check for NaN
        if (isnan(val) || isinf(val))
        {
            input_arr_d[in_idx12] = 0.0f;  // or set to 0.0f if you prefer
        }
        
    }
}

extern "C" __global__ void cuda_kernel_clip_and_nan_inf(
    float *input_arr_d,
    int nx,
    float min_value,
    float max_value
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
        float val = input_arr_d[in_idx12];

        if (isnan(val) || isinf(val))
        {
            input_arr_d[in_idx12] = 0.0f;  // or 0.0f
        }
        else
        {
            if (val < min_value)
            {
                input_arr_d[in_idx12] = min_value;
            }

            if (val > max_value)
            {
                input_arr_d[in_idx12] = max_value;
            }
        }
    }
}

extern "C" __global__ void cuda_kernel_clip(
    float *input_arr_d,
    int nx,
    float min_value,
    float max_value
)
{
    int in_idx12 = blockIdx.x * blockDim.x + threadIdx.x;

    if (in_idx12 < nx) 
    {
        if (input_arr_d[in_idx12] < min_value)
        {
            input_arr_d[in_idx12] = min_value;
        }

        if (input_arr_d[in_idx12] > max_value)
        {
            input_arr_d[in_idx12] = max_value;
        }
    }
}
'''
