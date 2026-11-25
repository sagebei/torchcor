import torch


@torch.jit.script
class Preconditioner:
    def __init__(self):
        self.PC = torch.tensor([1.0])

    def create_Jocobi(self, A):
        device, dtype = A.device, A.dtype

        A = A.coalesce()

        sparse_indices = A.indices()
        sparse_values = A.values()

        row_indices = sparse_indices[0, :]
        col_indices = sparse_indices[1, :]

        # Create a mask for diagonal elements (where row == col)
        diagonal_mask = row_indices == col_indices

        # Extract the diagonal values
        PC = torch.zeros(A.shape[0], device=device, dtype=dtype)
        PC[row_indices[diagonal_mask]] = sparse_values[diagonal_mask]

        self.PC = 1.0 / PC

    def apply(self, r):
        z = self.PC * r
        
        return z

