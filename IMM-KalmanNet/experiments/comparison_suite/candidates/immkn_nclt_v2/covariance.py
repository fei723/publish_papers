"""Spectral covariance floor with a stable gradient at repeated eigenvalues."""
import torch


class _SpectralFloor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, floor):
        eigenvalues, vectors = torch.linalg.eigh(matrix)
        ctx.save_for_backward(eigenvalues - floor, vectors)
        return (vectors * eigenvalues.clamp_min(floor).unsqueeze(-2)) @ vectors.mT

    @staticmethod
    def backward(ctx, grad_output):
        offsets, vectors = ctx.saved_tensors
        # Divided differences of max(lambda, floor). For eigenvalues on the
        # same side, use the exact slope, including repeated eigenvalues.
        above = offsets > 0
        both_above = above.unsqueeze(-1) & above.unsqueeze(-2)
        opposite = above.unsqueeze(-1) ^ above.unsqueeze(-2)
        magnitude = offsets.abs()
        denominator = magnitude.unsqueeze(-1) + magnitude.unsqueeze(-2)
        denominator = torch.where(opposite, denominator, 1.0)
        positive = offsets.clamp_min(0)
        fraction = (positive.unsqueeze(-1) + positive.unsqueeze(-2)) / denominator
        slopes = torch.where(opposite, fraction, both_above.to(offsets.dtype))
        symmetric_grad = (grad_output + grad_output.mT) * 0.5
        in_basis = vectors.mT @ symmetric_grad @ vectors
        return vectors @ (slopes * in_basis) @ vectors.mT, None


def spectral_floor(matrix, floor=1e-8):
    matrix = (matrix + matrix.mT) * 0.5
    if not torch.isfinite(matrix).all():
        raise FloatingPointError("Nonfinite covariance")
    return _SpectralFloor.apply(matrix, floor)
