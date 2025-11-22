"""
Helper module to safely import chromadb and patch default embedding function
to avoid onnxruntime DLL errors on Windows.
"""
import sys
import types

# Mock onnxruntime before any chromadb imports to prevent DLL errors
if 'onnxruntime' not in sys.modules:
    import importlib.util
    onnxruntime_mock = types.ModuleType('onnxruntime')
    onnxruntime_mock.__version__ = '1.0.0'
    # Add __spec__ attribute to prevent importlib errors
    spec = importlib.util.spec_from_loader('onnxruntime', loader=None)
    onnxruntime_mock.__spec__ = spec
    # Add common module attributes
    onnxruntime_mock.__file__ = '<mocked>'
    onnxruntime_mock.__path__ = []
    sys.modules['onnxruntime'] = onnxruntime_mock

# Import embedding_functions and patch DefaultEmbeddingFunction before chromadb imports
try:
    from chromadb.utils import embedding_functions
    
    # Patch DefaultEmbeddingFunction to use sentence-transformers
    original_default = embedding_functions.DefaultEmbeddingFunction
    
    def patched_default_embedding_function():
        """Patched default that uses sentence-transformers instead of ONNX"""
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    embedding_functions.DefaultEmbeddingFunction = patched_default_embedding_function
    
    # Patch ONNXMiniLM_L6_V2 to catch initialization errors
    original_onnx_init = embedding_functions.ONNXMiniLM_L6_V2.__init__
    
    def patched_onnx_init(self, *args, **kwargs):
        """Patched ONNX init that falls back to sentence-transformers on error"""
        try:
            original_onnx_init(self, *args, **kwargs)
        except (ValueError, ImportError, Exception):
            # Fallback to sentence-transformers if ONNX fails
            st_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            self._model = st_ef._model
            self._model_name = st_ef._model_name
    
    embedding_functions.ONNXMiniLM_L6_V2.__init__ = patched_onnx_init
    
except Exception as e:
    # If patching fails, continue anyway - will use explicit embedding function
    pass

# Now import chromadb - it should work with our patches
import chromadb
from chromadb.utils import embedding_functions

__all__ = ['chromadb', 'embedding_functions']

