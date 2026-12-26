#pragma once

#include <vector>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <initializer_list>

template <typename T>
class Matrix{
    size_t r,c;

    std::vector<std::vector<T>> data;

    public:
        Matrix () : r(0),c(0) {}
        Matrix(size_t r,size_t c,T val=0) : r(r),c(c),data(r,std::vector<T>(c,val)) {}
        Matrix(std::initializer_list<std::initializer_list<T>> d)
        {
            this->r=d.size();
            this->c=(this->rows() > 0) ? d.begin()->size() : 0;

            this->data.resize(this->r,std::vector<T>(this->c,static_cast<T>(0.0)));

            size_t i=0;
            for(const auto &row:d)
            {
                if (row.size() != cols()) 
                {
                    throw std::invalid_argument("Initializer list rows must have uniform column length.");
                }

                size_t j=0;
                for(const  auto &val:row)
                {
                    (*this)(i,j)=val;
                    ++j;
                }
                ++i;
            }
        }

        size_t rows() const { return this->r; }
        size_t cols() const { return this->c; }

        const T& operator()(size_t i,size_t j) const { return this->data[i][j]; }
        T& operator()(size_t i,size_t j) { return this->data[i][j]; }


        // map functions these functions perform some operation on every i,j and keep the dimensions of the matrix intact or return matrix of the same dimentions.
        
        template <typename Op>
        void map_in_place (Op op)
        {
            for(size_t i=0;i<this->rows();i++)
            {
                for(size_t j=0;j<this->cols();j++)
                {
                    (*this)(i,j)=op((*this)(i,j));
                }
            }
        }
        
        template <typename Op>
        Matrix<T> map (Op op) const
        {
            Matrix <T> res=(*this);
            res.map_in_place(op);
            return res;
        }
        
        template <typename Op>
        void binary_map_in_place (const Matrix<T> &rhs,Op op)
        {
            size_t m=this->rows(),n=this->cols();
            
            //when this matrix and the rhs matrix have the same dimensions.
            if(this->rows()==rhs.rows() && this->cols()==rhs.cols())
            {
                for(size_t i=0;i<m;i++)
                {
                    for(size_t j=0;j<n;j++)
                    {
                        (*this)(i,j)=op((*this)(i,j),rhs(i,j));
                    }
                }
            }
            
            //when this matrix and rhs matrix match in the dimension 0 but rhs dimension 1 is 1
            else if(this->rows()==rhs.rows() && rhs.cols()==1)
            {
                for(size_t i=0;i<m;i++)
                {
                    for(size_t j=0;j<n;j++)
                    {
                        (*this)(i,j)=op((*this)(i,j),rhs(i,0));
                    }
                }
            }

            //when this matrix and rhs matrix match in the dimension 1 but rhs dimension 0 is 1
            else if(this->cols()==rhs.cols() && rhs.rows()==1)
            {
                for(size_t i=0;i<m;i++)
                {
                    for(size_t j=0;j<n;j++)
                    {
                        (*this)(i,j)=op((*this)(i,j),rhs(0,j));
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
        Matrix<T> binary_map (const Matrix<T> &rhs,Op op) const
        {
            Matrix<T> res=(*this);
            res.binary_map_in_place(rhs,op);
            return res;
        }

        // these functions reduce the size of the matrix along either one or both the axis, these functions return different dimensions as opposed to the matrix's dimentions.

        template <typename Op>
        T reduce_all(T init,Op op) const
        {
            T result=init;
            size_t m=this->rows(),n=this->cols();

            for(size_t i=0;i<m;i++)
            {
                for(size_t j=0;j<n;j++)
                {
                    result=op(result,(*this)(i,j));
                }
            }
            
            return result;
        }

        template <typename Op>
        void reduce_dim1_out(T init,Op op,Matrix<T> &out) const
        {
            if (out.rows() != this->rows() || out.cols() != 1)
            {
                throw std::invalid_argument("Output matrix dimensions do not match result shape.");
            }

            size_t m=this->rows(),n=this->cols();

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

            this->reduce_dim1_out(init,op,result);

            return result;
        }

        template <typename Op>
        void reduce_dim0_out(T init,Op op,Matrix<T> &out) const
        {
            if (out.cols() != this->cols() || out.rows() != 1)
            {
                throw std::invalid_argument("Output matrix dimensions do not match result shape.");
            }
            size_t m=this->rows(),n=this->cols();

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

            this->reduce_dim0_out(init,op,result);

            return result;
        }

        // This is a standalone cross multiplication function between 2 matrices.
        
        void matrix_multiplication_out(const Matrix<T> &rhs,Matrix<T> &out) const
        {
            if(this->cols() != rhs.rows())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for multiplication.");
            }
            if (out.rows() != this->rows() || out.cols() != rhs.cols())
            {
                throw std::invalid_argument("Output matrix dimensions do not match result shape.");
            }

            size_t m=this->rows(),p=this->cols(),n=rhs.cols();

            for(size_t i=0;i<m;i++)
            {
                for(size_t k=0;k<p;k++)
                {
                    T tmp=(*this)(i,k);
                    for(size_t j=0;j<n;j++)
                    {
                        out(i,j)+=(tmp*rhs(k,j));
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

        // This is a standalone function to transpose the matrix.

        Matrix<T> transpose () const
        {
            size_t m=this->rows(),n=this->cols();

            Matrix<T> res(n,m);

            for(size_t i=0;i<n;i++)
            {
                for(size_t j=0;j<m;j++)
                {
                    res(i,j)=(*this)(j,i);
                }
            }

            return res;
        }

        // utility functions

        void fill(const T &val)
        {
            this->map_in_place([val](T){ return val; });
        }

        T max() const
        {
            T min_val = std::numeric_limits<T>::lowest();

            return this->reduce_all(min_val,[](T result,T e){ return std::max(result,e); });
        }

        T min() const
        {
            T max_val = std::numeric_limits<T>::max();

            return this->reduce_all(max_val,[](T result,T e){ return std::min(result,e); });
        }

        T sum () const
        {
            return this->reduce_all(static_cast<T>(0.0),[](T result,T e){ return result+e; });
        }
};