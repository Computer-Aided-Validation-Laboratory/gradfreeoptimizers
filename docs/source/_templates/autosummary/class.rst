{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
{% for method in methods if method != "__init__" %}
   .. automethod:: {{ method }}
{% endfor %}
