************************************************************************
-----------------------------------------------------------------------

newton_sparse.f90 is the main program:

- Needs newton_parameters.dat
- Calculates the fixed point using Newton's method.


-----------------------------------------------------------------------
************************************************************************
-----------------------------------------------------------------------

newton_parameters.dat

See below the parameters that I used for the two main examples in the paper.
The filenames are the ones that I used to use, feel free to change them.

------------------------------------

North-South case:

&Parameters
Ppc0=0.d0
Ppc_write1=0.d0
Ppc_write2=1.d3
dPpc0=5.d0
dPpclimit=1.d-12
/
&Newton
ntrial=13 ! number of trials to convergence
tolf=1.d-6 ! tolerance of the newton method
/
&fileName
extraPfile='nodesextrapower31_2' ! extra power file
dispFile='dispatch' ! dispatch file
resFile1='fixedpoint41_2' ! results file
resFile2='Jmatrix41_2' ! results file
/

------------------------------------

Central-East case:

&Parameters
Ppc0=0.d0
Ppc_write1=0.d0
Ppc_write2=1.d3
dPpc0=5.d0
dPpclimit=1.d-12
/
&Newton
ntrial=13 ! number of trials to convergence
tolf=1.d-6 ! tolerance of the newton method
/
&fileName
extraPfile='nodesextrapower33_1'
dispFile='dispatch' ! dispatch file
resFile1='fixedpoint43_1' ! results file
resFile2='Jmatrix43_1' ! results file
/

-----------------------------------------------------------------------
***********************************************************************
-----------------------------------------------------------------------
Pantagruel grid

See pantagruel_csv folder.

-----------------------------------------------------------------------
************************************************************************
-----------------------------------------------------------------------

Dispatch

File: dispatch_2022-02-03_10.00.csv

I used to run simulations for different days, which is why this option is implemented in the program. In the paper, as reference, I used a dispatch from yy=2022; mm=2; dd=3; hh=10.

-----------------------------------------------------------------------
***********************************************************************
-----------------------------------------------------------------------

Nodes extra power:

I used to run simulations where I simultaneously increased power in some nodes and decreased it in other nodes. These were specified in a file.

File North-South: nodesextrapower31_2_2022-02-03_10.00.csv
File Central-East: nodesextrapower33_1_2022-02-03_10.00.csv

-----------------------------------------------------------------------
***********************************************************************