#!/bin/bash
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=04:00:0    
#SBATCH --mail-user=lautraite.hadrien@courrier.uqam.ca
#SBATCH --mail-type=ALL
#SBATCH --gres=gpu:v100:1


cd $project/Conser-vision
module purge
module module load python/3.7.9 scipy-stack cuda/11
source ~/py37/bin/activate

cp -r /scratch/lauh/keras_structure.zip $SLURM_TMPDIR/keras_structure.zip
cd $SLURM_TMPDIR
unzip -qq $SLURM_TMPDIR/keras_structure.zip
rm -r keras_structure/train/id
rm -r keras_structure/valid/id

ls $SLURM_TMPDIR
cd $project/Conser-vision

python resnet.py $SLURM_TMPDIR
