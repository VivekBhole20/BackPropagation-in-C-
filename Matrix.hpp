#pragma once

#include <vector>
#include <stdexcept>
#include <algorithm>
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
            this->c=(this->r > 0) ? d.begin()->size() : 0;

            this->data.reserve(this->r);

            for(const auto &row:d)
                this->data.push_back(std::vector<T>(row));
        }

        size_t rows() const { return this->r; }
        size_t cols() const { return this->c; }

        const T& operator()(size_t i,size_t j) const { return this->data[i][j]; }
        T& operator()(size_t i,size_t j) { return this->data[i][j]; }

        void fill(T value)
        {
            for(auto &row:this->data)
                std::fill(row.begin(),row.end(),value);
        }

        template <typename Op>
        Matrix<T> map (Op op) const
        {
            Matrix <T> res(this->r,this->c);

            for(size_t i=0;i<this->r;i++)
            {
                for(size_t j=0;j<this->c;j++)
                {
                    res(i,j)=op((*this)(i,j));
                }
            }

            return res;
        }

        template <typename Op>
        void map_in_place (Op op)
        {
            for(size_t i=0;i<this->r;i++)
            {
                for(size_t j=0;j<this->c;j++)
                {
                    (*this)(i,j)=op((*this)(i,j));
                }
            }
        }
        
        template <typename Op>
        Matrix<T> binary_map (const Matrix<T> &rhs,Op op) const
        {
            if(this->r!=rhs.rows() || this->c!=rhs.cols())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for binary matrix operation");
            }

            size_t m=this->r,n=this->c;

            Matrix<T> res(m,n);

            for(size_t i=0;i<m;i++)
            {
                for(size_t j=0;j<n;j++)
                {
                    res(i,j)=op((*this)(i,j),rhs(i,j));
                }
            }

            return res;
        }

        template <typename Op>
        void binary_map_in_place (const Matrix<T> &rhs,Op op)
        {
            if(this->r!=rhs.rows() || this->c!=rhs.cols())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for binary matrix operation");
            }

            size_t m=this->r,n=this->c;

            for(size_t i=0;i<m;i++)
            {
                for(size_t j=0;j<n;j++)
                {
                    (*this)(i,j)=op((*this)(i,j),rhs(i,j));
                }
            }
        }

        Matrix<T> dot (const Matrix<T> &rhs) const
        {
            if(this->c != rhs.rows())
            {
                throw std::invalid_argument("Incompatible matrix dimensions for multiplication.");
            }

            size_t m=this->r,p=this->c,n=rhs.cols();
            Matrix<T> res(m,n,static_cast<T>(0.0));

            for(size_t i=0;i<m;i++)
            {
                for(size_t k=0;k<p;k++)
                {
                    T tmp=(*this)(i,k);
                    for(size_t j=0;j<n;j++)
                    {
                        res(i,j)+=(tmp*rhs(k,j));
                    }
                }
            }

            return res;
        }

        T sum() const
        {
            T total=static_cast<T>(0.0);

            size_t m=this->r,n=this->c;

            for(size_t i=0;i<m;i++)
            {
                for(size_t j=0;j<n;j++)
                {
                    total+=(*this)(i,j);
                }
            }

            return total;
        }

        Matrix<T> transpose () const
        {
            size_t m=this->r,n=this->c;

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
};