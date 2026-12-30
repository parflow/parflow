/*BHEADER**********************************************************************
*
*  Copyright (c) 1995-2024, Lawrence Livermore National Security,
*  LLC. Produced at the Lawrence Livermore National Laboratory. Written
*  by the Parflow Team (see the CONTRIBUTORS file)
*  <parflow@lists.llnl.gov> CODE-OCEC-08-103. All rights reserved.
*
*  This file is part of Parflow. For details, see
*  http://www.llnl.gov/casc/parflow
*
*  Please read the COPYRIGHT file or Our Notice and the LICENSE file
*  for the GNU Lesser General Public License.
*
*  This program is free software; you can redistribute it and/or modify
*  it under the terms of the GNU General Public License (as published
*  by the Free Software Foundation) version 2.1 dated February 1999.
*
*  This program is distributed in the hope that it will be useful, but
*  WITHOUT ANY WARRANTY; without even the IMPLIED WARRANTY OF
*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the terms
*  and conditions of the GNU General Public License for more details.
*
*  You should have received a copy of the GNU Lesser General Public
*  License along with this program; if not, write to the Free Software
*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
*  USA
**********************************************************************EHEADER*/
/* This file contains utility routines for ParFlow's Vector class.
 *
 * This file was modified from a corresponding PVODE package file to account
 * for the ParFlow Vector class and AMPS message-passing system.
 *
 * Routines included:
 *
 * PFVLinearSum(a, x, b, y, z)       z = a * x + b * y
 * PFVConstInit(c, z)                z = c
 * PFVProd(x, y, z)                  z_i = x_i * y_i
 * PFVDiv(x, y, z)                   z_i = x_i / y_i
 * PFVScale(c, x, z)                 z = c * x
 * PFVAbs(x, z)                      z_i = |x_i|
 * PFVInv(x, z)                      z_i = 1 / x_i
 * PFVAddConst(x, b, z)              z_i = x_i + b
 * PFVDotProd(x, y)                  Returns x dot y
 * PFVMaxNorm(x)                     Returns ||x||_{max}
 * PFVWrmsNorm(x, w)                 Returns sqrt((sum_i (x_i * w_i)^2)/length)
 * PFVWL2Norm(x, w)                  Returns sqrt(sum_i (x_i * w_i)^2)
 * PFVL1Norm(x)                      Returns sum_i |x_i|
 * PFVKINAtimesDQFusedReduce(uu, v, uscale, &sutsv, &vtv, &sq1norm) Fused reduction for KINSpgmrAtimesDQ
 * PFVMin(x)                         Returns min_i x_i
 * PFVMax(x)                         Returns max_i x_i
 * PFVConstrProdPos(c, x)            Returns FALSE if some c_i = 0 &
 *                                      c_i*x_i <= 0.0
 * PFVCompare(c, x, z)               z_i = (x_i > c)
 * PFVInvTest(x, z)                  Returns (x_i != 0 forall i), z_i = 1 / x_i
 * PFVCopy(x, y)                     y = x
 * PFVSum(x, y, z)                   z = x + y
 * PFVDiff(x, y, z)                  z = x - y
 * PFVNeg(x, z)                      z = - x
 * PFVScaleSum(c, x, y, z)           z = c * (x + y)
 * PFVScaleDiff(c, x, y, z)          z = c * (x - y)
 * PFVLin1(a, x, y, z)               z = a * x + y
 * PFVLin2(a, x, y, z)               z = a * x - y
 * PFVAxpy(a, x, y)                  y = y + a * x
 * PFVScaleBy(a, x)                  x = x * a
 *
 * PFVLayerCopy (a, b, x, y)         NBE: Extracts layer b from vector y, inserts into layer a of vector x
 ****************************************************************************/

#include "parflow.h"

#include <string.h>

#ifdef PARFLOW_HAVE_PYSTENCILS
#include "pystencils_vector_utilities.h"
#endif

#ifdef PARFLOW_HAVE_PYSTENCILS_FUSED_KERNELS
#include "pystencils_kinsol_atimesdq.h"
#endif

#ifdef PARFLOW_HAVE_CUDA
#include "pf_cudamalloc.h"
#endif

#define ZERO 0.0
#define ONE  1.0

/* Kinsol API is in C */
#ifdef __cplusplus
extern "C" {
#endif

void PFVLinearSum(
/* LinearSum : z = a * x + b * y              */
                  double  a,
                  Vector *x,
                  double  b,
                  Vector *y,
                  Vector *z)

{
  double c;
  Vector *v1, *v2;
  int test;

  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;

  if ((b == ONE) && (z == y))      /* BLAS usage: axpy y <- ax+y */
  {
    PFVAxpy(a, x, y);
    return;
  }

  if ((a == ONE) && (z == x))      /* BLAS usage: axpy x <- by+x */
  {
    PFVAxpy(b, y, x);
    return;
  }

  /* Case: a == b == 1.0 */

  if ((a == ONE) && (b == ONE))
  {
    PFVSum(x, y, z);
    return;
  }

  /* Cases: (1) a == 1.0, b = -1.0, (2) a == -1.0, b == 1.0 */

  if ((test = ((a == ONE) && (b == -ONE))) || ((a == -ONE) && (b == ONE)))
  {
    v1 = test ? y : x;
    v2 = test ? x : y;
    PFVDiff(v2, v1, z);
    return;
  }

  /* Cases: (1) a == 1.0, b == other or 0.0, (2) a == other or 0.0, b == 1.0 */
  /* if a or b is 0.0, then user should have called N_VScale */

  if ((test = (a == ONE)) || (b == ONE))
  {
    c = test ? b : a;
    v1 = test ? y : x;
    v2 = test ? x : y;
    PFVLin1(c, v1, v2, z);
    return;
  }

  /* Cases: (1) a == -1.0, b != 1.0, (2) a != 1.0, b == -1.0 */

  if ((test = (a == -ONE)) || (b == -ONE))
  {
    c = test ? b : a;
    v1 = test ? y : x;
    v2 = test ? x : y;
    PFVLin2(c, v1, v2, z);
    return;
  }

  /* Case: a == b */
  /* catches case both a and b are 0.0 - user should have called N_VConst */

  if (a == b)
  {
    PFVScaleSum(a, x, y, z);
    return;
  }

  /* Case: a == -b */

  if (a == -b)
  {
    PFVScaleDiff(a, x, y, z);
    return;
  }

  /* Do all cases not handled above:
   * (1) a == other, b == 0.0 - user should have called N_VScale
   * (2) a == 0.0, b == other - user should have called N_VScale
   * (3) a,b == other, a !=b, a != -b */

  BeginTiming(VectorUtilityRoutineIndex);

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VLinearSum(xp, yp, zp,
                         nx, ny, nz,
                         1, nx_x, nx_x * ny_x,
                         1, nx_y, nx_y * ny_y,
                         1, nx_z, nx_z * ny_z,
                         a, b);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = a * xp[i_x] + b * yp[i_y];
    });
#endif
  }
  IncFLOPCount(3 * VectorSize(z));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVConstInit(
/* ConstInit : z = c   */
                  double  c,
                  Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(z);
  Subgrid    *subgrid;

  Subvector  *z_sub;

  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VConstInit(zp,
                         nx, ny, nz,
                         1, nx_z, nx_z * ny_z,
                         c);
#else
    i_z = 0;
    BoxLoopI1(i, j, k, ix, iy, iz, nx, ny, nz,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = c;
    });
#endif
  }
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVProd(
/* Prod : z_i = x_i * y_i   */
             Vector *x,
             Vector *y,
             Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;

  grid = VectorGrid(x);
  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VProd(xp, yp, zp,
                    nx, ny, nz,
                    1, nx_x, nx_x * ny_x,
                    1, nx_y, nx_y * ny_y,
                    1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = xp[i_x] * yp[i_y];
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVDiv(
/* Div : z_i = x_i / y_i   */
            Vector *x,
            Vector *y,
            Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VDiv(xp, yp, zp,
                   nx, ny, nz,
                   1, nx_x, nx_x * ny_x,
                   1, nx_y, nx_y * ny_y,
                   1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = xp[i_x] / yp[i_y];
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVScale(
/* Scale : z = c * x   */
              double  c,
              Vector *x,
              Vector *z)
{
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  if (z == x)
  {       /* BLAS usage: scale x <- cx */
    PFVScaleBy(c, x);
    return;
  }

  if (c == ONE)
  {
    PFVCopy(x, z);
  }
  else if (c == -ONE)
  {
    PFVNeg(x, z);
  }
  else
  {
    BeginTiming(VectorUtilityRoutineIndex);

    ForSubgridI(sg, GridSubgrids(grid))
    {
      subgrid = GridSubgrid(grid, sg);

      z_sub = VectorSubvector(z, sg);
      x_sub = VectorSubvector(x, sg);

      ix = SubgridIX(subgrid);
      iy = SubgridIY(subgrid);
      iz = SubgridIZ(subgrid);

      nx = SubgridNX(subgrid);
      ny = SubgridNY(subgrid);
      nz = SubgridNZ(subgrid);

      nx_x = SubvectorNX(x_sub);
      ny_x = SubvectorNY(x_sub);
      nz_x = SubvectorNZ(x_sub);

      nx_z = SubvectorNX(z_sub);
      ny_z = SubvectorNY(z_sub);
      nz_z = SubvectorNZ(z_sub);

      zp = SubvectorElt(z_sub, ix, iy, iz);
      xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
      PyCodegen_VScale(xp, zp,
                       nx, ny, nz,
                       1, nx_x, nx_x * ny_x,
                       1, nx_z, nx_z * ny_z,
                       c);
#else
      i_x = 0;
      i_z = 0;
      BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
                i_x, nx_x, ny_x, nz_x, 1, 1, 1,
                i_z, nx_z, ny_z, nz_z, 1, 1, 1,
      {
        zp[i_z] = c * xp[i_x];
      });
#endif
    }

    IncFLOPCount(VectorSize(x));
    EndTiming(VectorUtilityRoutineIndex);
  }
}

void PFVAbs(
/* Abs : z_i = |x_i|   */
            Vector *x,
            Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VAbs(xp, zp,
                   nx, ny, nz,
                   1, nx_x, nx_x * ny_x,
                   1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_z = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = fabs(xp[i_x]);
    });
#endif
  }
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVInv(
/* Inv : z_i = 1 / x_i    */
            Vector *x,
            Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VInv(xp, zp,
                   nx, ny, nz,
                   1, nx_x, nx_x * ny_x,
                   1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_z = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = ONE / xp[i_x];
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVAddConst(
/* AddConst : z_i = x_i + b  */
                 Vector *x,
                 double  b,
                 Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VAddConst(xp, zp,
                        nx, ny, nz,
                        1, nx_x, nx_x * ny_x,
                        1, nx_z, nx_z * ny_z,
                        b);
#else
    i_x = 0;
    i_z = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = xp[i_x] + b;
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

double PFVDotProd(
/* DotProd = x dot y   */
                  Vector *x,
                  Vector *y)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;

  const double * __restrict__ yp;
  const double * __restrict__ xp;
  double sum = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;

  int sg, i, j, k, i_x, i_y;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    sum += PyCodegen_VDotProd_wrapper(xp, yp,
                                      nx, ny, nz,
                                      1, nx_x, nx_x * ny_x,
                                      1, nx_y, nx_y * ny_y,
                                      VDotProductTimingIndex);
#else
    i_x = 0;
    i_y = 0;
    BoxLoopReduceI2(sum,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
                    i_y, nx_y, ny_y, nz_y, 1, 1, 1,
                    VDotProductTimingIndex,
    {
      ReduceSum(sum, xp[i_x] * yp[i_y]);
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &sum);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Add);
  amps_FreeInvoice(result_invoice);

  IncFLOPCount(2 * VectorSize(x));

  EndTiming(VectorUtilityRoutineIndex);
  return(sum);
}

double PFVMaxNorm(
/* MaxNorm = || x ||_{max}   */
                  Vector *x)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;

  const double * __restrict__ xp;
  double max_val = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    max_val = PyCodegen_VMaxNorm_wrapper(xp,
                                         nx, ny, nz,
                                         1, nx_x, nx_x * ny_x,
                                         max_val);
#else
    i_x = 0;
    BoxLoopReduceI1(max_val,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
    {
      double xp_abs = fabs(xp[i_x]);
      ReduceMax(max_val, xp_abs);
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &max_val);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Max);
  amps_FreeInvoice(result_invoice);

  EndTiming(VectorUtilityRoutineIndex);
  return(max_val);
}

double PFVWrmsNorm(
/* WrmsNorm = sqrt((sum_i (x_i * w_i)^2)/length)  */
                   Vector *x,
                   Vector *w)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *w_sub;

  const double * __restrict__ wp;
  const double * __restrict__ xp;
  double sum = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_w, ny_w, nz_w;

  int sg, i, j, k, i_x, i_w;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);
    w_sub = VectorSubvector(w, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_w = SubvectorNX(w_sub);
    ny_w = SubvectorNY(w_sub);
    nz_w = SubvectorNZ(w_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    wp = SubvectorElt(w_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    sum += PyCodegen_VWrmsNormHelper_wrapper(wp, xp,
                                             nx, ny, nz,
                                             1, nx_w, nx_w * ny_w,
                                             1, nx_x, nx_x * ny_x);
#else
    i_x = 0;
    i_w = 0;

    BoxLoopReduceI2(sum,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
                    i_w, nx_w, ny_w, nz_w, 1, 1, 1,
    {
      double prod = xp[i_x] * wp[i_w];
      ReduceSum(sum, prod * prod);
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &sum);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Add);
  amps_FreeInvoice(result_invoice);

  IncFLOPCount(3 * VectorSize(x));

  EndTiming(VectorUtilityRoutineIndex);
  return(sqrt(sum / (x->size)));
}

double PFVWL2Norm(
/* WL2Norm = sqrt(sum_i (x_i * w_i)^2)  */
                  Vector *x,
                  Vector *w)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *w_sub;

  const double * __restrict__ wp;
  const double * __restrict__ xp;
  double sum = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_w, ny_w, nz_w;

  int sg, i, j, k, i_x, i_w;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);
    w_sub = VectorSubvector(w, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_w = SubvectorNX(w_sub);
    ny_w = SubvectorNY(w_sub);
    nz_w = SubvectorNZ(w_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    wp = SubvectorElt(w_sub, ix, iy, iz);

    i_x = 0;
    i_w = 0;

#ifdef PARFLOW_HAVE_PYSTENCILS
    sum += PyCodegen_VWrmsNormHelper_wrapper(wp, xp,
                                             nx, ny, nz,
                                             1, nx_w, nx_w * ny_w,
                                             1, nx_x, nx_x * ny_x);
#else
    BoxLoopReduceI2(sum,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
                    i_w, nx_w, ny_w, nz_w, 1, 1, 1,
    {
      const double prod = xp[i_x] * wp[i_w];
      ReduceSum(sum, prod * prod);
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &sum);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Add);
  amps_FreeInvoice(result_invoice);

  IncFLOPCount(3 * VectorSize(x));

  EndTiming(VectorUtilityRoutineIndex);
  return(sqrt(sum));
}

double PFVL1Norm(
/* L1Norm = sum_i |x_i|  */
                 Vector *x)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;

  const double * __restrict__ xp;
  double sum = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    sum += PyCodegen_VL1Norm_wrapper(xp,
                                     nx, ny, nz,
                                     1, nx_x, nx_x * ny_x);
#else
    i_x = 0;
    BoxLoopReduceI1(sum,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
    {
      ReduceSum(sum, fabs(xp[i_x]));
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &sum);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Add);
  amps_FreeInvoice(result_invoice);

  EndTiming(VectorUtilityRoutineIndex);
  return(sum);
}

#ifdef PARFLOW_HAVE_PYSTENCILS_FUSED_KERNELS
void PFVKINAtimesDQFusedReduce(
/* KINAtimesDQFusedReduce: fused reduction used by KINSpgmrAtimesDQ (kinsol/kinspgmr.c) to compute the following three quantities in a single pass over the data:
 *
 *   *sutsv   = (Du * uu) . (Du * v)
 *   *vtv     = (Du * v ) . (Du * v)
 *   *sq1norm = || Du * v ||_1
 */
                        Vector *uu,
                        Vector *v,
                        Vector *uscale,
                        double *sutsv,
                        double *vtv,
                        double *sq1norm)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(uu);
  Subgrid    *subgrid;

  Subvector  *uu_sub;
  Subvector  *v_sub;
  Subvector  *uscale_sub;

  const double * __restrict__ uup;
  const double * __restrict__ vp;
  const double * __restrict__ uscalep;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_uu, ny_uu, nz_uu;
  int nx_v, ny_v, nz_v;
  int nx_uscale, ny_uscale, nz_uscale;

  int sg;

  amps_Invoice result_invoice;

  *sutsv = ZERO;
  *vtv = ZERO;
  *sq1norm = ZERO;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    uu_sub = VectorSubvector(uu, sg);
    v_sub = VectorSubvector(v, sg);
    uscale_sub = VectorSubvector(uscale, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_uu = SubvectorNX(uu_sub);
    ny_uu = SubvectorNY(uu_sub);
    nz_uu = SubvectorNZ(uu_sub);

    nx_v = SubvectorNX(v_sub);
    ny_v = SubvectorNY(v_sub);
    nz_v = SubvectorNZ(v_sub);

    nx_uscale = SubvectorNX(uscale_sub);
    ny_uscale = SubvectorNY(uscale_sub);
    nz_uscale = SubvectorNZ(uscale_sub);

    uup = SubvectorElt(uu_sub, ix, iy, iz);
    vp = SubvectorElt(v_sub, ix, iy, iz);
    uscalep = SubvectorElt(uscale_sub, ix, iy, iz);

    /* the wrapper overwrites its outputs, so accumulate over the subgrids here */
    double sutsv_sub, vtv_sub, sq1norm_sub;
    PyCodegen_KINAtimesDQFusedReduce_wrapper(uscalep, uup, vp,
                                        nx, ny, nz,
                                        1, nx_uscale, nx_uscale * ny_uscale,
                                        1, nx_uu, nx_uu * ny_uu,
                                        1, nx_v, nx_v * ny_v,
                                        &sq1norm_sub, &sutsv_sub, &vtv_sub,
                                        KINAtimesDQFusedReduceTimingIndex);
    *sutsv += sutsv_sub;
    *vtv += vtv_sub;
    *sq1norm += sq1norm_sub;
  }

  result_invoice = amps_NewInvoice("%d%d%d", sutsv, vtv, sq1norm);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Add);
  amps_FreeInvoice(result_invoice);

  IncFLOPCount(6 * VectorSize(uu));

  EndTiming(VectorUtilityRoutineIndex);
}
#endif

double PFVMin(
/* Min = min_i(x_i)   */
              Vector *x)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;

  const double * __restrict__ xp;
  double min_val = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x;

  amps_Invoice result_invoice;

  result_invoice = amps_NewInvoice("%d", &min_val);

  grid = VectorGrid(x);

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);

    /* Get initial guess for min_val */
    if (sg == 0)
    {
#ifdef PARFLOW_HAVE_PYSTENCILS
      min_val = PyCodegen_VSumNorm_wrapper(xp,
                                           1, 1, 1,
                                           1, nx_x, nx_x * ny_x);
#else
      i_x = 0;
      BoxLoopReduceI1(min_val,
                      i, j, k, ix, iy, iz, 1, 1, 1,
                      i_x, nx_x, ny_x, nz_x, 1, 1, 1,
      {
        ReduceSum(min_val, xp[i_x]);
      });
#endif
    }

#ifdef PARFLOW_HAVE_PYSTENCILS
    min_val = PyCodegen_VMin_wrapper(xp,
                                     nx, ny, nz,
                                     1, nx_x, nx_x * ny_x,
                                     min_val);
#else
    i_x = 0;
    BoxLoopReduceI1(min_val,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
    {
      ReduceMin(min_val, xp[i_x]);
    });
#endif
  }

  amps_AllReduce(amps_CommWorld, result_invoice, amps_Min);
  amps_FreeInvoice(result_invoice);

  EndTiming(VectorUtilityRoutineIndex);
  return(min_val);
}

double PFVMax(
/* Max = max_i(x_i)   */
              Vector *x)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;

  const double * __restrict__ xp;
  double max_val = ZERO;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);

    /* Get initial guess for max_val */
    if (sg == 0)
    {
#ifdef PARFLOW_HAVE_PYSTENCILS
      max_val = PyCodegen_VSumNorm_wrapper(xp,
                                           1, 1, 1,
                                           1, nx_x, nx_x * ny_x);
#else
      i_x = 0;
      BoxLoopReduceI1(max_val,
                      i, j, k, ix, iy, iz, 1, 1, 1,
                      i_x, nx_x, ny_x, nz_x, 1, 1, 1,
      {
        ReduceSum(max_val, xp[i_x]);
      });
#endif
    }

#ifdef PARFLOW_HAVE_PYSTENCILS
    max_val = PyCodegen_VMax_wrapper(xp,
                                     nx, ny, nz,
                                     1, nx_x, nx_x * ny_x,
                                     max_val);
#else
    i_x = 0;

    BoxLoopReduceI1(max_val,
                    i, j, k, ix, iy, iz, nx, ny, nz,
                    i_x, nx_x, ny_x, nz_x, 1, 1, 1,
    {
      ReduceMax(max_val, xp[i_x]);
    });
#endif
  }

  result_invoice = amps_NewInvoice("%d", &max_val);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Max);
  amps_FreeInvoice(result_invoice);

  EndTiming(VectorUtilityRoutineIndex);
  return(max_val);
}

int PFVConstrProdPos(
/* ConstrProdPos: Returns a boolean FALSE if some c[i]!=0.0  */
/*                and x[i]*c[i]<=0.0 */
                     Vector *c,
                     Vector *x)
{
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *c_sub;
  Subvector  *x_sub;

  const double * __restrict__ cp;
  const double * __restrict__ xp;

  int *val = talloc(int, 1);

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_c, ny_c, nz_c;

  int sg, i, j, k, i_x, i_c;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    x_sub = VectorSubvector(x, sg);
    c_sub = VectorSubvector(c, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_c = SubvectorNX(c_sub);
    ny_c = SubvectorNY(c_sub);
    nz_c = SubvectorNZ(c_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    cp = SubvectorElt(c_sub, ix, iy, iz);

    *val = 1;
    i_c = 0;
    i_x = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_c, nx_c, ny_c, nz_c, 1, 1, 1,
    {
      if (cp[i_c] != ZERO)
      {
        if ((xp[i_x] * cp[i_c]) <= ZERO)
          *val = 0;
      }
    });
  }

  result_invoice = amps_NewInvoice("%i", val);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Min);
  amps_FreeInvoice(result_invoice);

  if (*val == 0)
  {
    tfree(val);
    return(FALSE);
  }
  else
  {
    tfree(val);
    return(TRUE);
  }
}

void PFVCompare(
/* Compare : z_i = (x_i > c)  */
                double  c,
                Vector *x,
                Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VCompare(xp, zp,
                       nx, ny, nz,
                       1, nx_x, nx_x * ny_x,
                       1, nx_z, nx_z * ny_z,
                       c);
#else
    i_x = 0;
    i_z = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = (fabs(xp[i_x]) >= c) ? ONE : ZERO;
    });
#endif
  }
  EndTiming(VectorUtilityRoutineIndex);
}


int PFVInvTest(
/* InvTest = (x_i != 0 forall i), z_i = 1 / x_i  */
               Vector *x,
               Vector *z)
{
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int *val = talloc(int, 1);

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;

  amps_Invoice result_invoice;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    z_sub = VectorSubvector(z, sg);
    x_sub = VectorSubvector(x, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    zp = SubvectorElt(z_sub, ix, iy, iz);
    xp = SubvectorElt(x_sub, ix, iy, iz);

    i_x = 0;
    i_z = 0;
    *val = 1;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      if (xp[i_x] == ZERO)
        *val = 0;
      else
        zp[i_z] = ONE / (xp[i_x]);
    });
  }

  result_invoice = amps_NewInvoice("%i", val);
  amps_AllReduce(amps_CommWorld, result_invoice, amps_Min);
  amps_FreeInvoice(result_invoice);

  if (*val == 0)
  {
    tfree(val);
    return(FALSE);
  }
  else
  {
    tfree(val);
    return(TRUE);
  }
}


/***************** Private Helper Functions **********************/

/**
 * Copies elements from vector X to vector Y.
 *
 * Includes ghost layer.
 *
 * Assumes X is same size as Y.
 *
 * @param x source vector
 * @param Y destination vector
 */
void PFVCopy(Vector *x,
             Vector *y)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid *grid = VectorGrid(x);
  int sg;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    Subvector  *x_sub = VectorSubvector(x, sg);
    Subvector  *y_sub = VectorSubvector(y, sg);

    tmemcpy(SubvectorData(y_sub), SubvectorData(x_sub), SubvectorDataSize(y_sub) * sizeof(double));
  }
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVSum(
/* Sum : z = x + y   */
            Vector *x,
            Vector *y,
            Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VSum(xp, yp, zp,
                   nx, ny, nz,
                   1, nx_x, nx_x * ny_x,
                   1, nx_y, nx_y * ny_y,
                   1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = xp[i_x] + yp[i_y];
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVDiff(
/* Diff : z = x - y  */
             Vector *x,
             Vector *y,
             Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VDiff(xp, yp, zp,
                    nx, ny, nz,
                    1, nx_x, nx_x * ny_x,
                    1, nx_y, nx_y * ny_y,
                    1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = xp[i_x] - yp[i_y];
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVNeg(
/* Neg : z = - x   */
            Vector *x,
            Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VNeg(xp, zp,
                   nx, ny, nz,
                   1, nx_x, nx_x * ny_x,
                   1, nx_z, nx_z * ny_z);
#else
    i_x = 0;
    i_z = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = -xp[i_x];
    });
#endif
  }
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVScaleSum(
/* ScaleSum : z = c * (x + y)   */
                 double  c,
                 Vector *x,
                 Vector *y,
                 Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VScaleSum(xp, yp, zp,
                        nx, ny, nz,
                        1, nx_x, nx_x * ny_x,
                        1, nx_y, nx_y * ny_y,
                        1, nx_z, nx_z * ny_z,
                        c);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = c * (xp[i_x] + yp[i_y]);
    });
#endif
  }
  IncFLOPCount(2 * VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVScaleDiff(
/* ScaleDiff : z = c * (x - y)   */
                  double  c,
                  Vector *x,
                  Vector *y,
                  Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VScaleDiff(xp, yp, zp,
                         nx, ny, nz,
                         1, nx_x, nx_x * ny_x,
                         1, nx_y, nx_y * ny_y,
                         1, nx_z, nx_z * ny_z,
                         c);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = c * (xp[i_x] - yp[i_y]);
    });
#endif
  }
  IncFLOPCount(2 * VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVLin1(
/* Lin1 : z = a * x + y   */
             double  a,
             Vector *x,
             Vector *y,
             Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VLin1(xp, yp, zp,
                    nx, ny, nz,
                    1, nx_x, nx_x * ny_x,
                    1, nx_y, nx_y * ny_y,
                    1, nx_z, nx_z * ny_z,
                    a);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = a * (xp[i_x]) + yp[i_y];
    });
#endif
  }
  IncFLOPCount(2 * VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVLin2(
/* Lin2 : z = a * x - y   */
             double  a,
             Vector *x,
             Vector *y,
             Vector *z)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;
  Subvector  *z_sub;

  const double * __restrict__ xp;
  const double * __restrict__ yp;
  double * __restrict__ zp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;
  int nx_z, ny_z, nz_z;

  int sg, i, j, k, i_x, i_y, i_z;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);
    z_sub = VectorSubvector(z, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    nx_z = SubvectorNX(z_sub);
    ny_z = SubvectorNY(z_sub);
    nz_z = SubvectorNZ(z_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);
    zp = SubvectorElt(z_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VLin2(xp, yp, zp,
                    nx, ny, nz,
                    1, nx_x, nx_x * ny_x,
                    1, nx_y, nx_y * ny_y,
                    1, nx_z, nx_z * ny_z,
                    a);
#else
    i_x = 0;
    i_y = 0;
    i_z = 0;
    BoxLoopI3(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
              i_z, nx_z, ny_z, nz_z, 1, 1, 1,
    {
      zp[i_z] = a * (xp[i_x]) - yp[i_y];
    });
#endif
  }
  IncFLOPCount(2 * VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVAxpy(
/* axpy : y = y + a * x   */
             double  a,
             Vector *x,
             Vector *y)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;

  const double * __restrict__ xp;
  double * __restrict__ yp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;
  int nx_y, ny_y, nz_y;

  int sg, i, j, k, i_x, i_y;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    nx_y = SubvectorNX(y_sub);
    ny_y = SubvectorNY(y_sub);
    nz_y = SubvectorNZ(y_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VAxpy(xp, yp,
                    nx, ny, nz,
                    1, nx_x, nx_x * ny_x,
                    1, nx_y, nx_y * ny_y,
                    a);
#else
    i_x = 0;
    i_y = 0;
    BoxLoopI2(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
              i_y, nx_y, ny_y, nz_y, 1, 1, 1,
    {
      yp[i_y] += a * (xp[i_x]);
    });
#endif
  }
  IncFLOPCount(2 * VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVScaleBy(
/* ScaleBy : x = x * a   */
                double  a,
                Vector *x)
{
  BeginTiming(VectorUtilityRoutineIndex);
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;

  double * __restrict__ xp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x;


  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);

#ifdef PARFLOW_HAVE_PYSTENCILS
    PyCodegen_VScaleBy(xp,
                       nx, ny, nz,
                       1, nx_x, nx_x * ny_x,
                       a);
#else
    i_x = 0;
    BoxLoopI1(i, j, k, ix, iy, iz, nx, ny, nz,
              i_x, nx_x, ny_x, nz_x, 1, 1, 1,
    {
      xp[i_x] = xp[i_x] * a;
    });
#endif
  }
  IncFLOPCount(VectorSize(x));
  EndTiming(VectorUtilityRoutineIndex);
}

void PFVLayerCopy(
/* NBE: Extract layer b from y and insert into layer a of x   */
                  int     a,
                  int     b,
                  Vector *x,
                  Vector *y)
{
  Grid       *grid = VectorGrid(x);
  Subgrid    *subgrid;

  Subvector  *x_sub;
  Subvector  *y_sub;

  const double * __restrict__ yp;
  double * __restrict__ xp;

  int ix, iy, iz;
  int nx, ny, nz;
  int nx_x, ny_x, nz_x;

  int sg, i, j, k, i_x, i_y;

  ForSubgridI(sg, GridSubgrids(grid))
  {
    subgrid = GridSubgrid(grid, sg);

    ix = SubgridIX(subgrid);
    iy = SubgridIY(subgrid);
    iz = SubgridIZ(subgrid);

    nx = SubgridNX(subgrid);
    ny = SubgridNY(subgrid);
    nz = SubgridNZ(subgrid);

    x_sub = VectorSubvector(x, sg);
    y_sub = VectorSubvector(y, sg);

    nx_x = SubvectorNX(x_sub);
    ny_x = SubvectorNY(x_sub);
    nz_x = SubvectorNZ(x_sub);

    xp = SubvectorElt(x_sub, ix, iy, iz);
    yp = SubvectorElt(y_sub, ix, iy, b);

    i_x = 0;
    i_y = 0;

    DeclareInc(jinc, kinc, nx, ny, nz, nx_x, ny_x, nz_x, 1, 1, 1);

    i_x = 0;
    i_y = 0;

    for (k = iz; k < iz + nz; k++)
    {
      if (k == a)
      {
        for (j = iy; j < iy + ny; j++)
        {
          for (i = ix; i < ix + nx; i++)
          {
            xp[i_x] = yp[i_y];
            i_x += 1;
            i_y += 1;
          }
          i_x += jinc;
          i_y += jinc;
        }
      }
      else
      {
        for (j = iy; j < iy + ny; j++)
        {
          for (i = ix; i < ix + nx; i++)
          {
            i_x += 1;
          }
          i_x += jinc;
        }
      }
      i_x += kinc;
    }
  }
  IncFLOPCount(2 * VectorSize(x));
}

#ifdef __cplusplus
} // extern "C"
#endif
