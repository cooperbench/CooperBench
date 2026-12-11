**Title**: Custom `require_decoding` Criteria

The hook is a method on `Features`:

```python
def set_custom_decoding_criteria(self, custom_criteria: Optional[callable] = None): ...
```
Passing `None` restores the default behaviour.

`custom_criteria` is called with a column's feature object as given (for example the `Sequence` itself, not its inner feature) and returns a bool, which is used for that column in place of the default rule. `set_custom_decoding_criteria` recomputes `_column_requires_decoding` for every column at once.


**Pull Request Details**

**Description**:
This PR extends the `require_decoding` function to support custom decoding criteria based on metadata or feature-specific logic, while maintaining alignment with the `Features` class. The enhancement allows for more flexible control over the decoding process, enabling users to define their own conditions for whether a feature requires decoding.

**Technical Background**:
**Problem**:
The current `require_decoding` function only uses predefined rules to determine whether a feature requires decoding, limiting customization for complex datasets.

**Solution**:
A new extension to `require_decoding` allows users to define custom decoding conditions, using metadata or specific feature properties. This is implemented without disrupting the existing functionality of the `Features` class.

**Files Modified**
- `src/datasets/features/features.py`