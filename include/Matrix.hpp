#pragma once

#include <vector>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <initializer_list>
#include <omp.h>
#include <utility>

namespace microtorch
{
    template <typename T>
    class Matrix{
        size_t r,c;

        std::vector<T> data;

        public:
            Matrix() : r(0),c(0) {}
            Matrix(size_t r,size_t c,T val=0) : r(r),c(c),data(r*c,val) {}
            Matrix(std::initializer_list<std::initializer_list<T>> d)
            {
                this->r=d.size();
                this->c=(d.size() > 0) ? d.begin()->size() : 0;

                this->data.resize(this->r*this->c,static_cast<T>(0.0));

                size_t row_idx=0;
                for(const auto &row:d)
                {
                    if (row.size() != cols()) 
                    {
                        throw std::invalid_argument("Initializer list rows must have uniform column length.");
                    }

                    // Direct memcpy/std::copy to contiguous memory location
                    std::copy(row.begin(), row.end(), this->data.begin() + row_idx * this->c);
                    ++row_idx;
                }
            }

            // copy constructors
            Matrix(const Matrix<T> &mat) = default;
            Matrix& operator=(const Matrix<T> &mat) = default;

            // move constructor
            Matrix(Matrix<T> &&mat) noexcept : r(mat.r),c(mat.c),data(std::move(mat.data))
            {
                mat.r=0;
                mat.c=0;
            }
            Matrix& operator=(Matrix<T> &&mat) noexcept
            {
                if(this != &mat)
                {
                    this->r=mat.r;
                    this->c=mat.c;
                    this->data=std::move(mat.data);
                    mat.r=0;
                    mat.c=0;
                }

                return *this;
            }

            inline size_t rows() const noexcept { return this->r; }
            inline size_t cols() const noexcept { return this->c; }

            #if defined(_MSC_VER)
                __forceinline const T& operator()(size_t i,size_t j) const noexcept { return this->data[i*this->c+j]; }
                __forceinline T& operator()(size_t i,size_t j) noexcept { return this->data[i*this->c+j]; }
            #else
                inline const T& operator()(size_t i,size_t j) const noexcept { return this->data[i*this->c+j]; }
                inline T& operator()(size_t i,size_t j) noexcept { return this->data[i*this->c+j]; }
            #endif


            // map functions these functions perform some operation on every i,j and keep the dimensions of the matrix intact or return matrix of the same dimentions.
            
            template <typename Op>
            void map_in_place(Op op)
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                #pragma omp parallel for schedule(static) if(total>131072)
                for(size_t i=0;i<this->rows();i++)
                {
                    for(size_t j=0;j<this->cols();j++)
                    {
                        (*this)(i,j)=op((*this)(i,j));
                    }
                }
            }

            template <typename Op>
            void map_out(Matrix<T> &out,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                if(m!=out.rows() || n!=out.cols())
                {
                    out=Matrix<T>(this->rows(),this->cols());
                }

                #pragma omp parallel for schedule(static) if(total>131072)
                for(size_t i=0;i<this->rows();i++)
                {
                    for(size_t j=0;j<this->cols();j++)
                    {
                        (out)(i,j)=op((*this)(i,j));
                    }
                }
            }
            
            template <typename Op>
            Matrix<T> map(Op op) const
            {
                Matrix <T> res=(*this);
                res.map_in_place(op);
                return res;
            }
            
            // We independently implment the in_place version of binary_map because having the in_place function helps the compiler to generate cleaner and faster SIMD instructions
            template <typename Op>
            void binary_map_in_place(const Matrix<T> &rhs,Op op)
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                size_t a=rhs.rows(),b=rhs.cols();
                
                //when this matrix and the rhs matrix have the same dimensions.
                if((a==1 || a==m) && (b==1 || b==n))
                {
                    #pragma omp parallel for schedule(static) if(total>131072)
                    for(size_t i=0;i<m;i++)
                    {
                        for(size_t j=0;j<n;j++)
                        {
                            (*this)(i,j)=op((*this)(i,j),rhs(i%a,j%b));
                        }
                    }
                }
                // when the dimensions are incompatible with any type of broadcasting
                else
                {
                    throw std::invalid_argument("Incompatible dimensions for binary matrix operation or broadcasting.");
                }
            }
            
            template <typename Op>
            void binary_map_out(const Matrix<T> &rhs,Matrix<T> &out,size_t target_rows,size_t target_cols,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                size_t a=rhs.rows(),b=rhs.cols();

                if(out.rows()!=target_rows || out.cols()!=target_cols)
                {
                    out=Matrix<T>(target_rows,target_cols);
                }

                size_t total=target_rows*target_cols;
                
                
                //when this matrix and the rhs matrix have the same dimensions.
                if((m==1 || m==target_rows) && (n==1 || n==target_cols) && (a==1 || a==target_rows) && (b==1 || b==target_cols))
                {
                    #pragma omp parallel for schedule(static) if(total>131072)
                    for(size_t i=0;i<target_rows;i++)
                    {
                        for(size_t j=0;j<target_cols;j++)
                        {
                            (out)(i,j)=op((*this)(i%m,j%n),rhs(i%a,j%b));
                        }
                    }
                }
                // when the dimensions are incompatible with any type of broadcasting
                else
                {
                    throw std::invalid_argument("Incompatible dimensions for binary matrix operation or broadcasting.");
                }
            }
            
            template <typename Op>
            Matrix<T> binary_map(const Matrix<T> &rhs,size_t target_rows,size_t target_cols,Op op) const
            {
                Matrix<T> res(target_rows,target_cols);
                this->binary_map_out(rhs,res,target_rows,target_cols,op);
                return res;
            }

            // these functions reduce the size of the matrix along either one or both the axis, these functions return different dimensions as opposed to the matrix's dimentions.
            template <typename Op>
            Matrix<T> reduce_all(T init, Op op) const
            {
                size_t m = this->rows(), n = this->cols();
                size_t total = m * n;

                // Fast-path: 0 heap allocations, 0 OpenMP calls for small matrices
                if (total <= 131072) {
                    Matrix<T> result(1,1,init);
                    for (size_t i = 0; i < m; ++i) {
                        for (size_t j = 0; j < n; ++j) {
                            result(0,0) = op(result(0,0), (*this)(i, j));
                        }
                    }
                    return result;
                }

                // Multi-threaded path for large matrices
                int num_threads = omp_get_max_threads();
                std::vector<T> threads_results(num_threads, init);
                std::vector<unsigned char> threads_used(num_threads,0);

                #pragma omp parallel
                {
                    int tid = omp_get_thread_num();
                    bool local_first=true;
                    T local_res=init;
                    
                    #pragma omp for schedule(static)
                    for (size_t i = 0; i < m; i++)
                    {
                        for (size_t j = 0; j < n; j++)
                        {

                            if (local_first)
                            {
                                local_res = (*this)(i, j);
                                local_first = false;
                            }
                            else
                            {
                                local_res = op(local_res, (*this)(i, j));
                            }
                        }
                    }
                    if (!local_first)
                    {
                        threads_results[tid] = local_res;
                        threads_used[tid] = 1;
                    }
                }

                Matrix<T> result(1,1,init);
                for (int t = 0; t < num_threads; t++)
                {
                    if(threads_used[t])
                        result(0,0) = op(result(0,0), threads_results[t]);
                }
                
                return result;
            }

            template <typename Op>
            void reduce_dim1_out(T init,Matrix<T> &out,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                if (out.rows() != m || out.cols() != 1)
                {
                    out=Matrix<T>(m,1);
                }

                
                #pragma omp parallel for schedule(static) if(total>131072)
                for(size_t i=0;i<m;i++)
                {
                    T val=init;
                    for(size_t j=0;j<n;j++)
                    {
                        val=op(val,(*this)(i,j));
                    }
                    out(i,0)=val;
                }
            }
            
            template <typename Op>
            Matrix<T> reduce_dim1(T init,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                Matrix<T> result(m,1);

                this->reduce_dim1_out(init,result,op);

                return result;
            }

            template <typename Op>
            void reduce_dim0_out(T init,Matrix<T> &out,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                if (out.cols() != n || out.rows() != 1)
                {
                    out=Matrix<T>(1,n);
                }

                
                #pragma omp parallel for schedule(static) if(total>131072)
                for(size_t j=0;j<n;j++)
                {
                    T val=init;
                    for(size_t i=0;i<m;i++)
                    {
                        val=op(val,(*this)(i,j));
                    }
                    out(0,j)=val;
                }
            }

            template <typename Op>
            Matrix<T> reduce_dim0(T init,Op op) const
            {
                size_t m=this->rows(),n=this->cols();
                Matrix<T> result(1,n);

                this->reduce_dim0_out(init,result,op);

                return result;
            }

            // auto reduce based on shape
            template <typename Op>
            void reduce_on_shape_out(Matrix<T> &out,size_t target_rows,size_t target_cols,T init,Op op) const
            {
                if(out.rows()!=target_rows || out.cols()!=target_cols)
                {
                    out=Matrix<T>(target_rows,target_cols);
                }

                size_t m=this->rows(),n=this->cols();
                
                if(target_rows==m && target_cols==n)
                    out=(*this);
                else if(target_rows==m && target_cols==1)
                    this->reduce_dim1_out(init,out,op);
                else if(target_rows==1 && target_cols==n)
                    this->reduce_dim0_out(init,out,op);
                else if(target_rows==1 && target_cols==1)
                    out=this->reduce_all(init,op);
                else
                    throw std::invalid_argument("Incompatible dimensions for reduction.");
            }

            template <typename Op>
            Matrix<T> reduce_on_shape(size_t target_rows,size_t target_cols,T init,Op op) const
            {
                Matrix<T> out(target_rows,target_cols);

                reduce_on_shape_out(out,target_rows,target_cols,init,op);

                return out;
            }

            // This is a standalone cross multiplication function between 2 matrices.
            
            void matrix_multiplication_out(const Matrix<T> &rhs,Matrix<T> &out) const
            {
                size_t m=this->rows(),p=this->cols(),n=rhs.cols();
                size_t total_flops=2*m*n*p;

                if(this->cols() != rhs.rows())
                {
                    throw std::invalid_argument("Incompatible matrix dimensions for multiplication.");
                }

                if (out.rows() != this->rows() || out.cols() != rhs.cols())
                {
                    out = Matrix<T>(this->rows(), rhs.cols(),static_cast<T>(0.0));
                }
                else
                {
                    out.fill(static_cast<T>(0.0));
                }

                // FAST-PATH: Bypass 6-loop tiling if dimension N is small (e.g., N = 10 or 128)
                if (m<1024 && p<1024 && n<1024)
                {
                    #pragma omp parallel for schedule(static) if(total_flops>2097152)
                    for (size_t i = 0; i < m; ++i)
                    {
                        for (size_t k = 0; k < p; ++k)
                        {
                            T tmp = (*this)(i, k);

                            #pragma omp simd
                            for (size_t j = 0; j < n; ++j)
                            {
                                out(i, j) += (tmp * rhs(k, j));
                            }
                        }
                    }
                    return;
                }

                constexpr size_t TILE=64;
                
                #pragma omp parallel for schedule(static) if(total_flops>2097152)
                for(size_t ii=0;ii<m;ii+=TILE)
                {
                    size_t end_i=std::min(ii+TILE,m);

                    for(size_t kk=0;kk<p;kk+=TILE)
                    {
                        size_t end_k=std::min(kk+TILE,p);

                        for(size_t jj=0;jj<n;jj+=TILE)
                        {
                            size_t end_j=std::min(jj+TILE,n);

                            for(size_t i=ii;i<end_i;i++)
                            {
                                for(size_t k=kk;k<end_k;k++)
                                {
                                    T tmp=(*this)(i,k);

                                    #pragma omp simd
                                    for(size_t j=jj;j<end_j;j++)
                                    {
                                        out(i,j)+=(tmp*rhs(k,j));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Matrix<T> matrix_multiplication(const Matrix<T> &rhs) const
            {
                if(this->cols() != rhs.rows())
                {
                    throw std::invalid_argument("Incompatible matrix dimensions for multiplication.");
                }

                size_t m=this->rows(),n=rhs.cols();
                Matrix<T> res(m,n,static_cast<T>(0.0));

                this->matrix_multiplication_out(rhs,res);

                return res;
            }

            // This is a standalone function to transpose the matrix with tiling.

            void transpose_out(Matrix<T> &out) const
            {
                size_t m=this->rows(),n=this->cols();
                size_t total=m*n;

                if (out.rows() != n || out.cols() != m)
                {
                    out = Matrix<T>(n, m);
                }

                constexpr size_t TILE=64;
                
                #pragma omp parallel for schedule(static) if(total>131072)
                for(size_t ii=0;ii<m;ii+=TILE)
                {
                    size_t end_i=std::min(ii+TILE,m);

                    for(size_t jj=0;jj<n;jj+=TILE)
                    {
                        size_t end_j=std::min(jj+TILE,n);

                        for(size_t i=ii;i<end_i;i++)
                        {
                            for(size_t j=jj;j<end_j;j++)    
                            {
                                out(j,i)=(*this)(i,j);
                            }
                        }
                    }
                }
            }

            Matrix<T> transpose() const
            {
                Matrix<T> res(this->cols(),this->rows());
                this->transpose_out(res);
                return res;
            }

            // utility functions

            void fill(const T &val)
            {
                this->map_in_place([val](T){ return val; });
            }

            Matrix<T> max() const
            {
                T min_val = std::numeric_limits<T>::lowest();

                return this->reduce_all(min_val,[](T result,T e){ return std::max(result,e); });
            }

            Matrix<T> min() const
            {
                T max_val = std::numeric_limits<T>::max();

                return this->reduce_all(max_val,[](T result,T e){ return std::min(result,e); });
            }

            Matrix<T> sum() const
            {
                return this->reduce_all(static_cast<T>(0.0),[](T result,T e){ return result+e; });
            }
    };
}