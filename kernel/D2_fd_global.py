# Generated from the CUDA source D2_fd_global.cu
D2_fd_global = '''



///__constant__ const float pi =3.141526;
///__constant__ const float pai=3.141526;

/// first  order: coe[ij +1 ] * 
/// second order: coe[ 0 ] +  coe[ ij ] * (* + *)
/// x axis is the fisrt dimension of input array





extern "C" __global__ void dx_1D_forw(float* input, float* output, float* coe, int dimx, float spatial_interval, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int in_idx;

        if((ix<dimx))
		{
                dimx=dimx+2*radius;
				
                ix=ix+radius;

                in_idx = ix;

                float sum=0.0f;

                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                    sum = sum + coe[ij+1] * (input[in_idx + (ij+1)] - input[in_idx - (ij)]);
 
                output[in_idx] = 1.0f * sum * spatial_interval;
        }
}



extern "C" __global__ void dx_1D_back(float* input, float* output, float* coe, int dimx, float spatial_interval, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int in_idx;

        if((ix<dimx))
		{
                dimx=dimx+2*radius;
				
                ix=ix+radius;

                in_idx = ix;

                float sum=0.0f;

                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                    sum = sum + coe[ij+1] * (input[in_idx + (ij)] - input[in_idx - (ij+1)]);
 
                output[in_idx] = 1.0f * sum * spatial_interval;
        }
}



extern "C" __global__ void dxx_1D(float* input, float* output, float* coe, int dimx, float spatial_interval, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int in_idx;

        if((ix<dimx))
		{
                dimx=dimx+2*radius;
				
                ix=ix+radius;

                in_idx = ix;

                float sum = coe[0] * input[in_idx];

                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                    sum = sum + coe[ij] * (input[in_idx + (ij)] + input[in_idx - (ij)]);
 
                output[in_idx] = 1.0f * sum * spatial_interval;
        }
}

extern "C" __global__ void grad_2D_forw(float* input, float* output1, float* output2, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij+1)] - input[in_idx - (ij)]); //ij+1           -(ij)

                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij+1)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output1[in_idx] = 1.0f * sumx * dx;

                output2[in_idx] = 1.0f * sumz * dz;
        }
}



extern "C" __global__ void div_2D_forw(float* input, float* output, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij+1)] - input[in_idx - (ij)]); //ij+1           -(ij)

                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij+1)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumx * dx + 1.0f * sumz * dz;
        }
}



extern "C" __global__ void dx_2D_forw(float* input, float* output, float* coe, int dimx, int dimz, float dx, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij+1)] - input[in_idx - (ij)]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumx * dx;
        }
}

extern "C" __global__ void dz_2D_forw(float* input, float* output, float* coe, int dimx, int dimz, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij+1)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumz * dz;
        }
}



extern "C" __global__ void grad_2D_back(float* input, float* output1, float* output2, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij)] - input[in_idx - (ij+1)]); //+ij           -(ij+1)

                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij+1)*dimx]); //+ij           -(ij+1)
                }

                output1[in_idx] = 1.0f * sumx * dx;

                output2[in_idx] = 1.0f * sumz * dz;
        }
}


extern "C" __global__ void div_2D_back(float* input, float* output, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij)] - input[in_idx - (ij+1)]); //+ij           -(ij+1)

                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij+1)*dimx]); //+ij           -(ij+1)

                    //sumx = sumx + coe[ij+1] * ( s_data1[tz][tx + (ij)] - s_data1[tz][tx - (ij+1)] ); //+ij           -(ij+1)

                    //sumz = sumz + coe[ij+1] * ( s_data1[tz + (ij)][tx] - s_data1[tz - (ij+1)][tx] );  //+ij           -(ij+1)
                }

                output[in_idx] = 1.0f * sumx * dx + 1.0f * sumz * dz;
        }
}

extern "C" __global__ void dx_2D_back(float* input, float* output, float* coe, int dimx, int dimz, float dx, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;;
                
                float    sumx=0.0f;
                
                //I must delete //#pragma unroll, I do not know the reason for this
                ////#pragma unroll  
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumx = sumx + coe[ij+1] * (input[in_idx + (ij)] - input[in_idx - (ij+1)]);  
                }

                output[in_idx] = 1.0f * sumx * dx; 
        }
}



extern "C" __global__ void dz_2D_back(float* input, float* output, float* coe, int dimx, int dimz, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;;
                
                float    sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 0; ij <= radius-1; ij++)
                {
                    sumz = sumz + coe[ij+1] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij+1)*dimx]);  
                }

                output[in_idx] = 1.0f * sumz * dz;
        }
}



extern "C" __global__ void dxx_2D(float* input, float* output, float* coe, int dimx, int dimz, float dx, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;;
                
                float    sumx=0.0f, sumz=0.0f;

                sumx = coe[0] * input[in_idx];
                sumz = sumx;
                
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] + input[in_idx - (ij)]); 
                }

                output[in_idx] = 1.0f * sumx * dx;  // *  d x *  d x, this is an error
        }
}


extern "C" __global__ void dzz_2D(float* input, float* output, float* coe, int dimx, int dimz, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;;
                
                float    sumz=0.0f;

                sumz = coe[0] * input[in_idx];
                
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimx] + input[in_idx - (ij)*dimx]);
                }

                output[in_idx] = 1.0f * sumz * dz;
        }
}



extern "C" __global__ void lap_2D(float* input, float* output, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;;
                
                float    sumx=0.0f, sumz=0.0f;

                sumx = coe[0] * input[in_idx];
                sumz = sumx;
                
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] + input[in_idx - (ij)]); 

                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimx] + input[in_idx - (ij)*dimx]);
                }

                output[in_idx] = 1.0f * sumx * dx + 1.0f * sumz * dz;
        }
}


extern "C" __global__ void lap_2D_double(double* input, double* output, double* coe, int dimx, int dimz, double dx, double dz, int radius)
{
        int ix = blockIdx.x * blockDim.x + threadIdx.x;
        int iz = blockIdx.y * blockDim.y + threadIdx.y;
        int in_idx;

        if ((ix < dimx) && (iz < dimz))
        {
                dimx = dimx + 2 * radius;
                dimz = dimz + 2 * radius;

                ix = ix + radius;
                iz = iz + radius;

                in_idx = iz * dimx + ix;  // ix * dimz + iz;;

                double sumx = 0.0, sumz = 0.0;

                sumx = coe[0] * input[in_idx];
                sumz = sumx;

                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] + input[in_idx - (ij)]);

                    sumz = sumz + coe[ij] * (input[in_idx + (ij) * dimx] + input[in_idx - (ij) * dimx]);
                }

                output[in_idx] = 1.0 * sumx * dx + 1.0 * sumz * dz;
        }
}


//////center difference for dx  and  dz
extern "C" __global__ void grad_2D(float* input, float* output1, float* output2, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] - input[in_idx - (ij)]); //ij+1           -(ij)

                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output1[in_idx] = 1.0f * sumx * dx;

                output2[in_idx] = 1.0f * sumz * dz;
        }
}



extern "C" __global__ void div_2D(float* input, float* output, float* coe, int dimx, int dimz, float dx, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f, sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] - input[in_idx - (ij)]); //ij+1           -(ij)

                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumx * dx + 1.0f * sumz * dz;
        }
}



extern "C" __global__ void dx_2D(float* input, float* output, float* coe, int dimx, int dimz, float dx, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumx=0.0f;
                
                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx = sumx + coe[ij] * (input[in_idx + (ij)] - input[in_idx - (ij)]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumx * dx;
        }
}

extern "C" __global__ void dz_2D(float* input, float* output, float* coe, int dimx, int dimz, float dz, int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;
        int in_idx;

        if((ix<dimx)&&(iz<dimz))
		{
                dimx=dimx+2*radius;
                dimz=dimz+2*radius;
				
                ix=ix+radius;
                iz=iz+radius;
                
				in_idx = iz*dimx+ix; //ix*dimz+iz;
                
                float    sumz=0.0f;
                
                //#pragma unroll
                for (int ij = 1; ij <= radius; ij++)
                {
                    sumz = sumz + coe[ij] * (input[in_idx + (ij)*dimx] - input[in_idx - (ij)*dimx]); //ij+1           -(ij)
                }

                output[in_idx] = 1.0f * sumz * dz;
        }
}



/* dxx_dzz_2D
 * Compute two individual second spatial derivatives in ONE kernel pass.
 * Reads input only once (vs. two separate passes for dxx_2D+dzz_2D).
 * Each derivative is written to its own output array for C-PML use.
 * 2-D analogue of dxx_dyy_dzz_3D.
 */
extern "C" __global__ void dxx_dzz_2D(
    float* input,
    float* output_dxx, float* output_dzz,
    float* coe,
    int dimx, int dimz,
    float dx2_inv, float dz2_inv,
    int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;

        if((ix<dimx)&&(iz<dimz))
        {
                dimx = dimx + 2*radius;
                dimz = dimz + 2*radius;

                ix = ix + radius;
                iz = iz + radius;

                int in_idx = iz*dimx + ix;

                float sumx = coe[0] * input[in_idx];
                float sumz = sumx;

                for (int ij = 1; ij <= radius; ij++)
                {
                    sumx += coe[ij] * (input[in_idx + ij]      + input[in_idx - ij]);
                    sumz += coe[ij] * (input[in_idx + ij*dimx] + input[in_idx - ij*dimx]);
                }

                output_dxx[in_idx] = sumx * dx2_inv;
                output_dzz[in_idx] = sumz * dz2_inv;
        }
}



/* dx_dz_dxx_dzz_2D
 * Centered first derivatives (coe1, standard coefficients) and second derivatives
 * (coe2) in x and z, all from ONE read of the input.  Used by the second-order
 * C-PML (Pasalic & McGarry 2010), which needs dp/dx, dp/dz and d2p/dx2, d2p/dz2.
 */
extern "C" __global__ void dx_dz_dxx_dzz_2D(
    float* input,
    float* output_dx, float* output_dz, float* output_dxx, float* output_dzz,
    float* coe1, float* coe2,
    int dimx, int dimz,
    float dx_inv, float dz_inv, float dx2_inv, float dz2_inv,
    int radius)
{
        int ix = blockIdx.x*blockDim.x+threadIdx.x;
        int iz = blockIdx.y*blockDim.y+threadIdx.y;

        if((ix<dimx)&&(iz<dimz))
        {
                dimx = dimx + 2*radius;
                dimz = dimz + 2*radius;

                ix = ix + radius;
                iz = iz + radius;

                int in_idx = iz*dimx + ix;

                float c   = input[in_idx];
                float sx1 = 0.0f, sz1 = 0.0f;
                float sx2 = coe2[0] * c;
                float sz2 = sx2;

                for (int ij = 1; ij <= radius; ij++)
                {
                    float xp = input[in_idx + ij],      xm = input[in_idx - ij];
                    float zp = input[in_idx + ij*dimx], zm = input[in_idx - ij*dimx];
                    sx1 += coe1[ij] * (xp - xm);
                    sz1 += coe1[ij] * (zp - zm);
                    sx2 += coe2[ij] * (xp + xm);
                    sz2 += coe2[ij] * (zp + zm);
                }

                output_dx [in_idx] = sx1 * dx_inv;
                output_dz [in_idx] = sz1 * dz_inv;
                output_dxx[in_idx] = sx2 * dx2_inv;
                output_dzz[in_idx] = sz2 * dz2_inv;
        }
}
'''
